# Additional observation errors, with the 785-vertex mesh.
args <- commandArgs(TRUE)
task <- match.arg(args[1], c("basis", "external", "fields", "native"))
args <- args[-1]
clock <- function() unname(proc.time()[3])
t0 <- clock()
source("code/model.R")

# Response order: observed PM rows, observed ozone rows. Mask 2021 in both.
joint_inputs <- function(resolution = 15) {
  d <- read.csv("data/model3.csv")
  loc <- as.matrix(read.csv("data/sites.csv"))
  xy <- loc[d$site, ]
  width <- diff(range(xy[, 1])) / resolution
  boundary <- inla.nonconvex.hull(xy, convex = .8, concave = -.1)
  mesh <- inla.mesh.2d(
    loc = xy, boundary = boundary, max.edge = c(.8, 6) * width,
    cutoff = width / 5, offset = c(width, diff(range(xy[, 2])) / 3)
  )
  cat("mesh", mesh$n, "\n")
  ip <- which(!is.na(d$pm))
  io <- which(!is.na(d$oz))
  both <- c(ip, io)
  n <- length(ip)
  m <- length(io)
  pm <- seq_along(both) <= n
  training <- d$year[both] < 2021
  value <- c(d$pm[ip], d$oz[io])
  A <- inla.spde.make.A(mesh, xy[both, ], group = d$month[both], n.group = 12)
  stopifnot(max(abs(rowSums(A) - 1)) < 1e-6)
  X <- cbind(intercept = 1, as.matrix(d[6:13]))
  X2 <- bdiag(X[ip, ], X[io, ])
  yr <- sparseMatrix(i = seq_along(both), j = d$year[both] - 2016 + 5 * (!pm), x = 1, dims = c(n + m, 10))
  wk <- Diagonal(x = 1.0 * pm)
  Bp <- wk %*% A
  Bo <- A - Bp
  obs <- sparseMatrix(i = which(training), j = seq_len(sum(training)), x = 1, dims = c(n + m, sum(training)))
  O <- cbind(Bp, Bo, Bo, yr, X2, obs)
  list(mesh = mesh, O = O, pm = pm, training = training, value = value, idx = both)
}

if (task == "basis") {
  m <- joint_inputs(15)$mesh
  A <- inla.spde.make.A(m, as.matrix(read.csv("data/sites.csv")))
  q <- inla.spde2.pcmatern(m, alpha = 2, prior.range = c(10, .9), prior.sigma = c(.5, .1))
  fe <- inla.mesh.fem(m, order = 2)
  D <- Diagonal(x = 1 / sqrt(diag(fe$c0)))
  e <- eigen(as.matrix(D %*% fe$g1 %*% D), symmetric = TRUE)
  U <- as.matrix(A %*% D %*% e$vectors)
  for (r in c(.8, 2.917, 10)) {
    Q <- inla.spde2.precision(q, theta = c(log(r), log(.618)))
    k <- sqrt(8) / r
    S <- tcrossprod(sweep(U, 2, sqrt(4 * pi) * k * .618 / (k^2 + e$values), "*"))
    cat("station covariance", r, relerr(S, as.matrix(A %*% solve(Q, t(A)))), "\n")
    stopifnot(relerr(S, as.matrix(A %*% solve(Q, t(A)))) < 1e-8)
  }
  write_table(data.frame(ev = e$values, t(U)), "joint_basis")
  quit(save = "no")
}
if (task == "native") {
  representation <- match.arg(args[1], c("site", "mesh"))
  threads <- "4:1"
  compile13 <- function() {
    path <- tempfile()
    dir.create(path)
    file.create(file.path(path, "omp.h"))
    dst <- file.path(path, "eb13.so")
    mac <- Sys.info()[["sysname"]] == "Darwin"
    rc <- system2(Sys.getenv("CC", "cc"), c(
      "-O3", "-fPIC",
      if (mac) "-dynamiclib" else "-shared",
      paste0("-I", shQuote(path)), paste0("-I", shQuote(system.file("include", package = "INLA"))),
      "code/eb13.c", "-o", shQuote(dst), if (mac) c("-framework", "Accelerate") else c("-llapack", "-lblas"), "-lm"
    ))
    stopifnot(rc == 0)
    dst
  }
  lib <- compile13()
} else {
  route <- match.arg(args[1], c("dense", "cycle"))
  start <- match.arg(args[2], c("A", "B", "fixed"))
  representation <- match.arg(args[3], c("mesh", "site"))
}
resolution <- 15L

a <- joint_inputs(resolution)
m <- a$mesh
d <- read.csv("data/model3.csv")
stopifnot(m$n == 785)
site <- d$site[a$idx]
mo <- d$month[a$idx]
At <- inla.spde.make.A(m, as.matrix(read.csv("data/sites.csv")))
fe <- inla.mesh.fem(m, order = 2)
D <- Diagonal(x = 1 / sqrt(diag(fe$c0)))
e <- eigen(as.matrix(D %*% fe$g1 %*% D), symmetric = TRUE)
U <- as.matrix(At %*% D %*% e$vectors)
ev <- e$values
write_table(data.frame(ev = ev, t(U)), "joint_basis")

t1 <- clock()
if (task == "native") {
  rc <- system2(Sys.getenv("PYTHON3", "python3"), c("-u", "code/solvers.py", "seed"))
  stopifnot(rc == 0L)
  h <- read.csv("results/joint_refit_hyper.csv")$estimate
  tr <- read.csv("results/joint_train.csv")
  k <- which(a$training)
  N <- length(k)
  np <- sum(a$pm[k])
  ne <- N - np
  stopifnot(length(h) == 13, all(a$idx[k] == tr$row), all(a$pm[k] == as.logical(tr$pm)))
  p <- 12 * m$n
  O <- a$O
  Yp <- O[, 3 * p + 1:5]
  Yo <- O[, 3 * p + 5 + 1:5]
  X <- O[, 3 * p + 10 + 1:18]
  E <- O[, 3 * p + 28 + ((np + 1):N)]
  t2 <- clock()
  is_site <- representation == "site"
  if (is_site) {
    # Start with a row basis for the ozone locations. Extend this same
    # basis to the union so a shared value can be copied by an index.
    o3 <- sort(unique(site[!a$pm]))
    z <- qr(t(U[o3, ]), LAPACK = TRUE)
    ranktol <- max(dim(U)) * .Machine$double.eps * abs(qr.R(z)[1, 1])
    nv <- sum(abs(diag(qr.R(z))) > ranktol)
    vrows <- o3[z$pivot[seq_len(nv)]]
    V <- qr.Q(z)[, seq_len(nv)]
    resid <- U - tcrossprod(U %*% V, V)
    aug <- qr(t(resid), LAPACK = TRUE)
    nw <- sum(abs(diag(qr.R(qr(t(U), LAPACK = TRUE)))) > ranktol)
    wrows <- c(vrows, aug$pivot[seq_len(nw - nv)])
    stopifnot(!anyDuplicated(wrows), nw == 169, nv == 156)
    L <- t(qr.coef(qr(t(U[wrows, ]), LAPACK = TRUE), t(U)))
    L[abs(L) < 1.e-12] <- 0
    err <- relerr(U, L %*% U[wrows, ])
    stopifnot(err < 5e-14, max(abs(L[o3, (nv + 1):nw])) < 1e-12)
    B <- U[wrows, ]
    W <- Matrix(L, sparse = TRUE)
    V <- W[, 1:nv]
    cov <- function(z, n) {
      k2 <- 8 / z[1]^2
      tcrossprod(sweep(B[1:n, ], 2, sqrt(4 * pi * k2) * z[2] / (k2 + ev), "*"))
    }
    Sw <- cov(h[1:2], nw)
    Sv <- cov(h[4:5], nv)
    scales <- sqrt(diag(chol2inv(chol(Sw))) + c(diag(chol2inv(chol(Sv))), numeric(nw - nv)))
    spapply <- function(shared, x) (if (shared) Sw else Sv) %*% x
    ij <- as.matrix(expand.grid(i = 1:nw, j = 1:nw))
    pattern <- cbind(ij, matrix(0, nrow(ij), 3))
  } else {
    nw <- nv <- m$n
    scales <- rep(1, nw)
    err <- 0
    B <- numeric(0)
    W <- V <- At
    G <- fe$g1
    M <- fe$c0
    G2 <- G %*% Diagonal(x = 1 / diag(M)) %*% G
    ij <- as.matrix(summary(as(as(abs(G2) + abs(G) + M, "generalMatrix"), "CsparseMatrix"))[, 1:2])
    pattern <- cbind(ij, G2[ij], G[ij], M[ij])
    sp <- inla.spde2.pcmatern(m, alpha = 2, prior.range = c(10, .9), prior.sigma = c(.5, .1))
    Qw <- inla.spde2.precision(sp, theta = log(h[1:2]))
    Qv <- inla.spde2.precision(sp, theta = log(h[4:5]))
    spapply <- function(shared, x) as.matrix(solve(if (shared) Qw else Qv, x))
  }
  compact <- pattern[pattern[, 1] <= nv & pattern[, 2] <= nv, ]
  move <- function(i, j) {
    z <- compact
    z[, 1] <- z[, 1] + i
    z[, 2] <- z[, 2] + j
    z
  }
  block <- rbind(pattern, move(nw, 0), move(0, nw), move(nw, nw))
  block <- block[order(block[, 1], block[, 2]), , drop = FALSE]
  b <- nw + nv
  nf <- 12 * b
  stopifnot(all(block[, 1] >= 1 & block[, 2] <= b), sum(block[, 1] == block[, 2]) == b)
  edges <- 12 * (sum(block[, 1] <= block[, 2]) + nrow(block)) + 9 + 18 + ne * 2
  block[, 1:2] <- block[, 1:2] - 1
  # The observation design uses the two combined fields separately.
  idx <- site + (mo - 1) * nrow(At)
  W12 <- kronecker(Diagonal(12), W)[idx, ]
  V12 <- kronecker(Diagonal(12), V)[idx, ]
  Ap <- Diagonal(x = as.numeric(a$pm)) %*% W12
  Ao <- Diagonal(x = as.numeric(!a$pm)) %*% V12
  ord <- as.vector(rbind(matrix(seq_len(12 * nw), nw, 12), 12 * nw + matrix(seq_len(12 * nv), nv, 12)))
  field <- cbind(Ap, Ao)[, ord] %*% Diagonal(x = 1 / rep(c(scales, scales[1:nv]), 12))
  O <- drop0(cbind(field, Yp, X, E))
  A <- O[k, ]
  # Fixed translation chosen with the same five initial Newton steps as
  # the conditional comparison. INLA receives the exact shifted prior mean.
  rt <- function(r) solve(((1 + r^2) * Diagonal(12) - r * (P + t(P))) / (1 - r^2))
  v <- tr$score
  rw <- crossprod(W12[k, ], v * ifelse(a$pm[k], 1, h[10]))
  rv <- crossprod(Ao[k, ], v)
  w <- spapply(TRUE, matrix(rw, nrow = nw)) %*% rt(h[3])
  e0 <- spapply(FALSE, matrix(rv, nrow = nv)) %*% rt(h[6])
  uv <- (h[8]^abs(outer(1:5, 1:5, "-")) / h[7]) %*% crossprod((Yp + h[9] * Yo)[k, ], v)
  year <- d$year[a$idx[k[!a$pm[k]]]] - 2017
  co <- as.numeric(crossprod(X[k, ], v)) * 1000
  err0 <- v[-seq_len(np)] / h[13]
  Z <- rbind(as.matrix(w) * scales, as.matrix(e0 + h[10] * w[1:nv, ]) * scales[1:nv])
  origin <- c(as.numeric(Z), as.numeric(uv), co, err0 + h[9] * as.numeric(uv)[year + 1])
  eta0 <- as.numeric(A %*% origin)
  stopifnot(length(origin) == nf + 23 + ne, relerr(eta0, tr$eta + c(numeric(np), err0)) < 1.e-6)
  y <- a$value[k] - ifelse(a$pm[k], 2, 3.9)
  init <- h
  pos <- c(1, 2, 4, 5, 7, 11:13)
  ar <- c(3, 6, 8)
  init[pos] <- log(h[pos])
  init[ar] <- atanh(h[ar])
  scl <- c(.13, .13, .15, .13, .13, .15, .7, .6, .05, .06, .04, .05, .12)
  lat <- c(1:10, 13)
  obs <- 11:12
  rate <- uniroot(function(x) (1 - exp(-x)) / (1 - exp(-sqrt(2) * x)) - .95, c(.1, 15), tol = 1e-12)$root
  sta <- c(
    as.numeric(is_site), nw, nv, ne, m$n, nrow(block), 1, sum(log(diag(fe$c0))), rate, edges,
    sum(log(scales)) + sum(log(scales[1:nv])), init[lat], scl[lat], tabulate(year + 1, 5),
    year, origin, ev, scales, as.numeric(t(block)), as.numeric(B)
  )
  settings <- c(1, init[obs], scl[obs], 1276.212, np, y - eta0)
  cat("graph", length(origin), edges, "rank", nw, nv, "relative projection error", err, "\n")
  model <- inla.cgeneric.define("inla_cgeneric_pollutants", lib, n = length(origin), parameters = sta)
  cb <- inla.cloglike.define("inla_cloglike_eb13", lib, parameters = settings)
  form <- y ~ -1 + f(id, model = model, rankdef = 0, constr = FALSE, diagonal = 0)
  dat <- list(y = inla.mdata(as.numeric(seq_len(N))), id = seq_along(origin))
  t3 <- clock()
  out <- inla(form,
    data = dat, family = "cloglike", control.family = list(cloglike = cb),
    control.predictor = list(A = A, compute = FALSE), control.compute = list(mlik = TRUE, return.marginals = FALSE),
    control.inla = list(
      strategy = "gaussian", int.strategy = "eb", control.vb = list(enable = FALSE), cmin = 0,
      tolerance.f = 5.e-8, tolerance.g = 5.e-5, tolerance.x = 2.e-6,
      tolerance.step = 5.e-8, h = .001, num.gradient = "central",
      step.len = .002, stencil = 7
    ),
    control.mode = list(), inla.mode = "compact", num.threads = threads, safe = FALSE, verbose = TRUE
  )
  t4 <- clock()
  print(out$mode$theta)
  print(out$summary.hyperpar)
  print(out$mlik)
  par <- h
  stopifnot(length(out$mode$theta) == 13, all(is.finite(out$mode$theta)))
  ord <- c(obs, lat)
  par[ord] <- init[ord] + scl[ord] * as.numeric(out$mode$theta)
  par[ar] <- tanh(par[ar])
  par[pos] <- exp(par[pos])
  bfit <- out$summary.random$id
  bfit$mean <- bfit$mean + origin
  tst <- !a$training
  pred <- as.numeric(O[tst, ] %*% bfit$mean) + ifelse(a$pm[tst], 2, 3.9 + par[9] * bfit$mean[nf + 5])
  write_table(data.frame(row = a$idx[tst], pm = a$pm[tst], location = pred), "native_pred")
  ix <- nf + c(5 + 1:18, 1:5)
  write_table(data.frame(mode = bfit$mean[ix], sd = bfit$sd[ix]), "native_coeff")
  write_table(data.frame(name = read.csv("results/joint_refit_hyper.csv")$name, estimate = par), "active_hyper")
  t5 <- clock()
  stats <- data.frame(
    representation = representation, operation = "estimate", mesh = t1 - t0, initial = t2 - t1,
    design = t3 - t2, inla = t4 - t3, extract = t5 - t4, elapsed = t5 - t0, vertices = m$n, dimension = length(origin),
    shared = nw, ozone = nv, qr_error = err, neval = out$misc$nfunc,
    mode_status = if (length(out$mode$status)) out$mode$status else NA_integer_,
    inla_version = as.character(packageVersion("INLA"))
  )
  print(stats)
  print(par)
  write_table(stats, "active_time")
  quit(save = "no")
}

# Fixed parameters or external empirical Bayes

cmd <- if (start == "fixed") c("code/solvers.py", "seed") else c("code/solvers.py", route, start)
status <- system2(Sys.getenv("PYTHON3", "python3"), c("-u", cmd))
if (status != 0) stop("Python stage failed")
t2 <- clock()
h <- read.csv("results/joint_refit_hyper.csv")$estimate
tr <- read.csv("results/joint_train.csv")
k <- which(a$training)
N <- length(k)
np <- sum(a$pm[k])
stopifnot(length(h) == 13, all(a$idx[k] == tr$row), all(a$pm[k] == as.logical(tr$pm)))
p <- 12 * m$n
O <- a$O
Y <- O[, 3 * p + 1:5] + h[9] * O[, 3 * p + 5 + 1:5]
X <- O[, 3 * p + 10 + 1:18]
E <- O[, 3 * p + 28 + ((np + 1):N)]
if (representation == "mesh") {
  sp <- inla.spde2.pcmatern(m, alpha = 2, prior.range = c(10, .9), prior.sigma = c(.5, .1))
}
field_model <- function(hp, shared) {
  r <- hp[3]
  qt <- ((1 + r^2) * Diagonal(12) - r * (P + t(P))) / (1 - r^2)
  if (representation == "mesh") {
    Qs <- inla.spde2.precision(sp, theta = log(hp[1:2]))
    AA <- if (shared) O[, 1:p] + h[10] * O[, p + 1:p] else O[, 2 * p + 1:p]
    apply_cov <- function(v) as.numeric(solve(Qs, matrix(v, ncol = 12)) %*% solve(qt))
    err <- 0
  } else {
    # Pivoted QR identifies the independent rows of the interpolation.
    # Threshold only roundoff, and test reconstruction before proceeding.
    use <- if (shared) rep(TRUE, length(site)) else !a$pm
    ix <- sort(unique(site[use]))
    weight <- if (shared) ifelse(a$pm, 1, h[10]) else as.numeric(!a$pm)
    k2 <- 8 / hp[1]^2
    z <- qr(t(U[ix, ]), LAPACK = TRUE)
    rr <- qr.R(z)
    rk <- sum(abs(diag(rr)) > max(dim(U)) * .Machine$double.eps * abs(rr[1, 1]))
    kk <- seq_len(rk)
    idx <- ix[z$pivot[kk]]
    L <- matrix(0, nrow(U), rk)
    L[ix[z$pivot], ] <- t(backsolve(rr[kk, kk], rr[kk, ]))
    L[abs(L) < 1e-12] <- 0
    err <- relerr(U[ix, ], L[ix, ] %*% U[idx, ])
    stopifnot(err < 5e-14)
    M <- sweep(U[idx, ], 2, sqrt(4 * pi * k2) * hp[2] / (k2 + ev), "*")
    SS <- tcrossprod(M)
    Qs <- chol2inv(chol(SS))
    # Normalize the diagonal to improve conditioning, with the inverse
    # rescaling of the interpolation matrix. No diagonal nugget is added.
    scale <- as.vector(sqrt(diag(Qs)))
    Qs <- Qs / outer(scale, scale)
    SS <- SS * outer(scale, scale)
    L <- sweep(L, 2, scale, "/")
    AA <- Diagonal(x = weight) %*% kronecker(Diagonal(12), Matrix(L, sparse = TRUE))[site + nrow(U) * (mo - 1), ]
    apply_cov <- function(v) as.numeric(SS %*% matrix(v, ncol = 12) %*% solve(qt))
  }
  list(
    Q = forceSymmetric(kronecker(qt, Matrix(Qs, sparse = TRUE))), F = apply_cov, O = AA, err = err,
    sites = if (representation == "site") idx else NULL, scale = if (representation == "site") scale else NULL
  )
}
q1 <- field_model(h[1:3], TRUE)
q2 <- field_model(h[4:6], FALSE)
O <- drop0(cbind(q1$O, q2$O, Y, X, E))
A <- O[k, ]
V <- h[8]^abs(outer(1:5, 1:5, "-")) / h[7]
Q <- forceSymmetric(bdiag(q1$Q, q2$Q, solve(V), .001 * Diagonal(18), h[13] * Diagonal(N - np)))
v <- tr$score
rhs <- as.numeric(crossprod(A, v))
n1 <- ncol(q1$Q)
n2 <- ncol(q2$Q)
nf <- n1 + n2
origin <- c(
  q1$F(rhs[1:n1]), q2$F(rhs[n1 + 1:n2]), as.numeric(V %*% rhs[nf + 1:5]),
  rhs[nf + 5 + 1:18] * 1000, rhs[-seq_len(nf + 23)] / h[13]
)
y <- a$value[k] - ifelse(a$pm[k], 2, 3.9)
lam <- 1 / (1 / h[11] + 1 / 1276.212)
e0 <- as.numeric(A %*% origin)
zeroerr <- relerr(as.numeric(Q %*% origin), rhs)
cat("prior equation residual", zeroerr, "\n")
stopifnot(zeroerr < 1e-7)
rate <- sqrt(h[12])
w <- exp((e0 - y) * rate)
maxima <- inla.cloglike.define("inla_cloglike_tilt", compile_prior(),
  settings = c(rate, 0, as.numeric(rbind(w, rate - v)))
)
form <- y ~ -1 + f(id,
  model = "generic0", Cmatrix = Q, constr = FALSE, rankdef = 0,
  diagonal = 0, hyper = list(prec = list(initial = 0, fixed = TRUE))
)
dat <- list(
  y = list(
    ifelse(a$pm[k], y - e0 - v / lam, NA_real_),
    inla.mdata(ifelse(!a$pm[k], as.numeric(seq_len(N)), NA_real_))
  ),
  id = seq_along(origin)
)
t3 <- clock()
out <- inla(form,
  data = dat, family = c("gaussian", "cloglike"),
  control.family = list(list(hyper = list(prec = list(initial = log(lam), fixed = TRUE))), list(cloglike = maxima)),
  control.predictor = list(A = A, compute = FALSE), control.compute = list(mlik = TRUE, return.marginals = FALSE),
  control.inla = list(strategy = "gaussian", int.strategy = "eb", control.vb = list(enable = FALSE), cmin = 0),
  inla.mode = "compact", num.threads = "2:1", safe = FALSE, verbose = TRUE
)
t4 <- clock()
tst <- !a$training
b <- out$summary.random$id
b$mean <- b$mean + origin
offset <- ifelse(a$pm[tst], 2, 3.9)
pred <- as.numeric(O[tst, ] %*% b$mean) + offset
ix <- nf + c(5 + 1:18, 1:5)
write_table(data.frame(row = a$idx[tst], pm = a$pm[tst], location = pred), "native_pred")
write_table(data.frame(mode = b$mean[ix], sd = b$sd[ix]), "native_coeff")
iw <- (nf + 24):length(origin)
write_table(data.frame(mode = b$mean[iw], sd = b$sd[iw]), "native_ozone")
# The raw mlik of the translated likelihood is not comparable across shifts.
if (start != "fixed") {
  pr <- read.csv("results/joint_refit_pred.csv")
  stopifnot(all(a$idx[tst] == pr$row))
  cf <- read.csv("results/joint_refit_coeff.csv")
  cat("reference deviations", max(abs(pred - pr$location)), max(abs(b$sd[ix[1:22]] - cf$sd)), "\n")
}
t5 <- clock()
stats <- data.frame(
  method = route, start = start, representation = representation,
  mesh = t1 - t0, estimation = t2 - t1, construct = t3 - t2, inla = t4 - t3, extract = t5 - t4, elapsed = t5 - t0,
  vertices = m$n, resolution = resolution, dimension = nrow(Q), shared = n1 / 12, ozone = n2 / 12, qr_error = max(q1$err, q2$err),
  origin_error = zeroerr, inla_version = as.character(packageVersion("INLA"))
)
print(stats)
write_table(stats, "package_time")

if (task == "fields") {
  # Fit the original pair of models and also return all conditional field
  # means and SDs, in the order [field, month, vertex]. The paired timer
  # stops only when the R process has written every requested summary.
  stopifnot(resolution == 15L)
  write_table(data.frame(vertex = seq_len(m$n), lon = m$loc[, 1], lat = m$loc[, 2]), "vertices")
  tv <- m$graph$tv
  write_table(data.frame(a = tv[, 1], b = tv[, 2], c = tv[, 3]), "triangles")
  if (representation == "mesh") {
    writeBin(c(b$mean[1:nf], b$sd[1:nf]), "results/fields.bin")
  } else {
    # Use the posterior summaries from the two station bases. Undo the
    # diagonal rescaling used in field_model before handing them to Python.
    send_sites <- function(group, idx, name) {
      stopifnot(length(group$sites) == length(idx) / 12)
      v <- data.frame(site = group$sites, mode = b$mean[idx] / group$scale, sd = b$sd[idx] / group$scale)
      write_table(v, name)
    }
    send_sites(q1, seq_len(n1), "sites_shared")
    send_sites(q2, n1 + seq_len(n2), "sites_ozone")
    Umesh <- as.matrix(D %*% e$vectors)
    writeBin(as.numeric(Umesh), "results/meshbasis.bin")
    # Schur complement for ozone measurement errors at the INLA mode.
    eta <- as.numeric(A %*% b$mean)
    w <- rep(lam, N)
    ii <- (np + 1):N
    w[ii] <- h[13] * plogis(log(h[12] / h[13]) + sqrt(h[12]) * (eta[ii] - y[ii]))
    stopifnot(all(w > 0), all(is.finite(w)))
    writeBin(w, "results/weight.bin")
    status <- system2(Sys.getenv("PYTHON3", "python3"), c("-u", "code/solvers.py", "fields"))
    stopifnot(status == 0)
  }
  write_table(data.frame(seconds = clock() - t5), "postprocess")
}
