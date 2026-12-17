suppressPackageStartupMessages(library(INLA))

# Spatial and temporal precision matrices

suppressPackageStartupMessages(library(Matrix))
options(digits = 16)
write_table <- function(x, stem) write.csv(x, file.path("results", paste0(stem, ".csv")), row.names = FALSE)
tick <- function() 1000 * as.numeric(Sys.time())
norm2 <- function(x) sqrt(sum(x * x))
relerr <- function(x, ref) norm2(x - ref) / max(1e-15, norm2(ref))
fac <- function(M, old = NULL) {
  M <- forceSymmetric(M)
  if (!is.null(old)) return(update(old, M))
  M@factors <- list()
  Cholesky(M, perm = TRUE, LDL = FALSE, super = NA)
}
ld <- function(L) as.numeric(determinant(L, sqrt = FALSE)$modulus)
slv <- function(L, b) as.matrix(solve(L, b))
ds <- function(R, b) backsolve(R, forwardsolve(t(R), b))
month_index <- 0:11
B <- cbind(rep(1 / sqrt(12), 12), cos(2 * pi * outer(month_index, 1:5) / 12) / sqrt(6),
           sin(2 * pi * outer(month_index, 1:5) / 12) / sqrt(6), (-1)^month_index / sqrt(12))
groups <- list(1L, c(2, 7), c(3, 8), c(4, 9), c(5, 10), c(6, 11), 12L)
mult <- lengths(groups)
P <- sparseMatrix(i = 1:12, j = (1:12) %% 12 + 1L, x = 1)
time_info <- function(rho) {
  stopifnot(abs(rho) < 1)
  a <- 1 + rho^2 - 2 * rho * cos(2 * pi * month_index / 12)
  c0 <- mean(1 / a)
  Q <- forceSymmetric(c0 * ((1 + rho^2) * Diagonal(12) - rho * (P + t(P))))
  list(Q = Q, mu = a[1:7] * c0)
}
# P1 elements with a southwest--northeast diagonal; mass lumping.
geometry <- function(side) {
  n <- side^2
  h <- 1 / (side - 1)
  a <- as.vector(matrix(1:n, side, side)[-side, -side])
  triangles <- rbind(cbind(a, a + 1, a + 1 + side), cbind(a, a + side, a + 1 + side))
  mass <- tabulate(triangles, n) * h^2 / 6
  i <- c(triangles[, 1], triangles[, 2])
  j <- c(triangles[, 2], triangles[, 3])
  E <- sparseMatrix(i = rep(seq_along(i), 2), j = c(i, j), x = rep(c(1, -1), each = length(i)), dims = c(length(i), n))
  G <- crossprod(E) / 2
  stopifnot(abs(sum(mass) - 1) < 1e-12, max(abs(rowSums(G))) < 1e-12)
  list(side = side, n = n, G = G, mass = mass)
}
spatial <- function(g, kappa, tau) {
  K <- g$G + Diagonal(x = g$mass * kappa^2)
  forceSymmetric(K %*% Diagonal(x = 1 / g$mass) %*% K / (4 * pi * kappa^2 * tau^2))
}
project <- function(xy, g) {
  stopifnot(all(xy >= 0 & xy <= 1))
  z <- xy * (g$side - 1)
  cell <- pmin(floor(z), g$side - 2L)
  u <- z[, 1] - cell[, 1]; v <- z[, 2] - cell[, 2]
  a <- 1 + cell[, 1] + g$side * cell[, 2]
  ix <- cbind(a, a + ifelse(u >= v, 1, g$side), a + g$side + 1)
  w <- cbind(1 - pmax(u, v), abs(u - v), pmin(u, v))
  A <- drop0(sparseMatrix(i = rep(seq_along(a), 3), j = as.vector(ix), x = as.vector(w), dims = c(nrow(xy), g$n)))
  mseq <- seq(0, 1, length.out = g$side)
  nodes <- as.matrix(expand.grid(x = mseq, y = mseq))
  stopifnot(max(abs(rowSums(A) - 1)) < 1e-12, max(abs(A %*% nodes - xy)) < 1e-12)
  A
}
panel <- function(g, A, N, Y, Y2) {
  stopifnot(sum(N) > 0, all(N >= 0), all(Y[N == 0] == 0), nrow(A) == nrow(N), ncol(N) == 12)
  list(g = g, A = A, N = N, Y = Y, ss = sum(Y2), n = sum(N), s = nrow(A))
}
california <- function(side = 23L) {
  d <- read.csv("data/monthly.csv")
  loc <- read.csv("data/sites.csv")
  xy <- cbind(loc$longitude * cos(37 * pi / 180), loc$latitude)
  xy <- sweep(xy, 2, apply(xy, 2, function(x) mean(range(x)))) / 12 + .5
  g <- geometry(side); A <- project(xy, g)
  mat <- function(x) matrix(x, nrow(loc), 12)
  stopifnot(all(d$site == rep(1:181, 12)), all(d$month == rep(1:12, each = 181)))
  a <- panel(g, A, mat(d$n), mat(d$sy), mat(d$sy2))
  a$test <- mat(d$test)
  a
}
# Month-invariant baselines. A tie favours the largest count.
basecounts <- function(N, rule) switch(rule,
  mode = apply(N, 1, function(v) {z <- table(v);max(as.numeric(names(z)[z == max(z)]))}),
  ceiling = apply(N, 1, max), zero = rep(0, nrow(N)), full = rep(max(N), nrow(N)), stop("rule"))
design <- function(d, rule = "mode") {
  b <- basecounts(d$N, rule)
  delta <- d$N - b
  ii <- which(delta != 0, arr.ind = TRUE)
  j <- ii[, 1]; t <- ii[, 2]; r <- length(j)
  list(b = b, idx = ii, j = j, t = t, sign = sign(delta[ii]), root = sqrt(abs(delta[ii])),
       r = r, lag = outer(t, t, "-"), active = sort(unique(j)))
}
plan <- function(kappa = 8, tau = 1, rho = .8, sigma = .35) list(kappa = kappa, tau = tau, rho = rho, sigma = sigma)
# Build the observed Hessian directly, in physical months.
observe <- function(A, N) {
  bdiag(lapply(1:12, function(i) crossprod(A, Diagonal(x = N[, i]) %*% A)))
}

# Reference solvers and likelihoods

# Inputs for repeated evaluations at fixed geometry, counts and observations.
prepare <- function(d, method, rule = "mode") {
  z <- list(d = d, method = method)
  if (method == "joint") z$obs <- forceSymmetric(observe(d$A, d$N))
  else {
    z$c <- design(d, rule)
    if (method == "mesh") z$M <- forceSymmetric(crossprod(d$A, Diagonal(x = z$c$b) %*% d$A))
  }
  z
}
# Cache lifetime is one scan through a panel. A cold call has its own environment.
spatial_part <- function(z, p, cache) {
  if (!identical(cache$k, p$kappa)) {
    cache$k <- p$kappa
    cache$Q <- spatial(z$d$g, p$kappa, 1)
    cache$L <- fac(cache$Q, cache$L)
    cache$ld <- ld(cache$L)
    if (z$method == "station") {
      cache$R <- slv(cache$L, as.matrix(t(z$d$A)))
      cache$G <- as.matrix(z$d$A %*% cache$R)
      b <- sqrt(z$c$b)
      cache$eig <- eigen(cache$G * tcrossprod(b), symmetric = TRUE)
      cache$Z <- b * cache$eig$vectors
      cache$W <- cache$G %*% cache$Z
    }
  }
  invisible(NULL)
}
# Solve (J+D)v=w and compute log|det(J+D)|. Both Cholesky arguments
# are SPD; positives are added before any observations are removed.
signed_solve <- function(D, w, sign) {
  a <- which(sign > 0); b <- which(sign < 0)
  v <- numeric(length(w)); logdet <- 0
  if (length(a)) {
    f <- chol(diag(length(a)) + D[a, a, drop = FALSE])
    logdet <- 2 * sum(log(diag(f)))
    v[a] <- ds(f, w[a])
  }
  if (length(b)) {
    T <- diag(length(b)) - D[b, b, drop = FALSE]
    h <- -w[b]
    if (length(a)) {
      E <- D[a, b, drop = FALSE]
      U <- ds(f, E)
      T <- T + crossprod(E, U)
      h <- h + as.numeric(crossprod(E, v[a]))
    }
    g <- chol(T)
    logdet <- logdet + 2 * sum(log(diag(g)))
    v[b] <- ds(g, h)
    if (length(a)) v[a] <- v[a] - as.numeric(U %*% v[b])
  }
  list(v = v, ld = logdet)
}
spectral_apply <- function(r, block) {
  h <- r %*% B
  out <- lapply(seq_along(groups), function(k) block(k, h[, groups[[k]], drop = FALSE]))
  tcrossprod(do.call(cbind, out)[, order(unlist(groups)), drop = FALSE], B)
}
# Every route returns the full latent mean and the normalized log likelihood.
fit <- function(z, p, cache = new.env(parent = emptyenv())) {
  t0 <- tick()
  d <- z$d; A <- d$A; n <- d$g$n
  v <- p$sigma^2; a <- p$tau^2
  tt <- time_info(p$rho); mu <- tt$mu / a
  spatial_part(z, p, cache)
  ell0 <- d$n * log(2 * pi * v) + d$ss / v
  logQ <- 12 * cache$ld + n * sum(mult * log(mu))
  core <- 0; fix <- 0
  if (z$method == "joint") {
    H <- forceSymmetric(kronecker(tt$Q, cache$Q) / a + z$obs / v)
    cache$joint <- fac(H, cache$joint)
    rhs <- as.numeric(crossprod(A, d$Y / v))
    x <- matrix(slv(cache$joint, rhs), n, 12)
    ratio <- ld(cache$joint) - logQ
    quad <- sum(rhs * as.numeric(x))
    core <- tick() - t0
  } else {
    u <- z$c; sel <- u$active
    if (z$method == "mesh") {
      fs <- vector("list", 7)
      for (k in 1:7) {
        fs[[k]] <- fac(mu[k] * cache$Q + z$M / v, cache$mesh)
        if (is.null(cache$mesh)) cache$mesh <- fs[[k]]
      }
      ratio <- sum(mult * vapply(fs, ld, 0.0)) - logQ
      applyP <- function(r) spectral_apply(as.matrix(crossprod(A, r)),
                                     function(k, h) slv(fs[[k]], h))
      if (u$r) {
        As <- A[sel, , drop = FALSE]; At <- as.matrix(t(As))
        C <- function(k) as.matrix(As %*% slv(fs[[k]], At))
      }
    } else {
      stopifnot(z$method == "station")
      # R=Q_0^{-1} A', G=A R.  eig of sqrt(b) G sqrt(b) at unit scale.
      lam <- cache$eig$values
      den <- outer(lam, mu, function(l, q) l + v * q)
      stopifnot(min(den) > 0)
      ratio <- sum(mult * colSums(log1p(outer(lam, 1 / (v * mu)))))
      applyP <- function(r) {
        tmp <- spectral_apply(r, function(k, h)
          (h - cache$Z %*% (crossprod(cache$W, h) / den[, k])) / mu[k])
        cache$R %*% tmp
      }
      if (u$r) {
        W <- cache$W[sel, , drop = FALSE]; G <- cache$G[sel, sel, drop = FALSE]
        C <- function(k) (G - tcrossprod(sweep(W, 2, den[, k], "/"), W)) / mu[k]
      }
    }
    x <- applyP(d$Y / v)
    core <- tick() - t0
    if (u$r) {
      j <- match(u$j, sel)
      D <- matrix(0, u$r, u$r)
      for (k in 1:7) D <- D + (mult[k] / 12) * cos((2 * pi * (k - 1) / 12) * u$lag) * C(k)[j, j, drop = FALSE]
      root <- u$root / p$sigma
      D <- D * tcrossprod(root)
      sol <- signed_solve(D, root * as.matrix(A %*% x)[u$idx], u$sign)
      diff <- matrix(0, d$s, 12); diff[u$idx] <- root * sol$v
      x <- x - applyP(diff)
      ratio <- ratio + sol$ld
      fix <- tick() - t0 - core
    }
    quad <- sum(d$Y * as.matrix(A %*% x)) / v
  }
  value <- -(ell0 + ratio - quad) / 2
  list(x = x, ll = value, ratio = ratio, base_ms = core, correction_ms = fix, ms = tick() - t0)
}
# Independent validation: covariance of nonempty cell averages, plus all
# within-cell deviations with their Jacobian. Q_t inverted in physical time.
dense_fit <- function(d, p, uncertainty = FALSE) {
  Q <- spatial(d$g, p$kappa, p$tau)
  R <- slv(fac(Q), as.matrix(t(d$A)))
  G <- as.matrix(d$A %*% R)
  Ct <- solve(as.matrix(time_info(p$rho)$Q))
  k <- which(d$N > 0, arr.ind = TRUE); i <- k[, 1]; t <- k[, 2]
  N <- d$N[k]; y <- d$Y[k] / N; v <- p$sigma^2
  V <- Ct[t, t] * G[i, i] + diag(v / N, length(i))
  f <- chol(V); alpha <- as.numeric(ds(f, y))
  w <- matrix(0, d$s, 12); w[k] <- alpha
  x <- R %*% w %*% Ct
  ll <- -.5 * (length(y) * log(2 * pi) + 2 * sum(log(diag(f))) + sum(y * alpha) +
        (sum(N) - length(y)) * log(2 * pi * v) + sum(log(N)) + (d$ss - sum(N * y^2)) / v)
  out <- list(ll = ll, x = x)
  if (uncertainty) {
    dest <- which(!is.na(d$test), arr.ind = TRUE)
    C <- G[i, dest[, 1], drop = FALSE] * Ct[t, dest[, 2], drop = FALSE]
    out$sd <- sqrt(v + diag(G)[dest[, 1]] * diag(Ct)[dest[, 2]] - colSums(forwardsolve(t(f), C)^2))
  }
  out
}

# Calendar and Fourier parameterizations

inla.setOption(num.threads = "1:1")
# Fixed parameter from the 23 by 23 likelihood scan. Use on all meshes.
qplan <- plan(12, .5, .75, .4)
# Calendar coordinates, a rotation of the latent field alone, or a joint
# rotation of the latent field and the balanced part of the observation model.
problem <- function(d, par, route) {
  n <- d$g$n;s <- d$s;tq <- time_info(par$rho)
  qs <- spatial(d$g, par$kappa, par$tau)
  basis <- if (route == 'calendar') diag(12) else B
  tqrot <- if (route == 'calendar') tq$Q else Diagonal(x = tq$mu[c(1:6, 2:6, 7)])
  Q <- forceSymmetric(kronecker(tqrot, qs))
  ybar <- d$Y / pmax(d$N, 1)
  b <- if (route == "split") apply(d$N, 1, min) else rep(0, s)
  extra <- d$N - b
  idx <- which(extra > 0)
  Am <- kronecker(Diagonal(12), d$A)
  y <- sqrt(extra[idx]) * ybar[idx]
  O <- Diagonal(x = sqrt(extra[idx])) %*% Am[idx, , drop = FALSE]
  if (route != "calendar") O <- O %*% kronecker(Matrix(basis, sparse = TRUE), Diagonal(n))
  if (any(b > 0)) {
    k <- which(b > 0)
    y <- c(as.numeric((sqrt(b[k]) * ybar[k, , drop = FALSE]) %*% basis), y)
    O <- rbind(kronecker(Diagonal(12), Diagonal(x = sqrt(b[k])) %*% d$A[k, , drop = FALSE]), O)
  }
  O <- drop0(O)
  # Restore the likelihood constant for the compressed observations and
  # the fixed generic0 structural normalizer in the tested INLA version.
  half_ld <- .5 * (12 * ld(fac(qs)) + n * sum(mult * log(tq$mu)))
  const <- -.5 * ((d$n - length(y)) * log(2 * pi * par$sigma^2) + (d$ss - sum(y * y)) / par$sigma^2)
  list(Q = Q, O = O, y = y, const = const, half_ld = half_ld, F = basis, prec = 1 / par$sigma^2)
}
# Precision is either fixed or integrated under a Gamma(shape, rate) prior.
gaussian_fit <- function(z, estimate = FALSE, marginals = FALSE, lincomb = NULL) {
  Q <- z$Q
  formula <- y ~ -1 + f(id, model = "generic0", Cmatrix = Q, constr = FALSE,
                        rankdef = 0, diagonal = 0,
                        hyper = list(prec = list(initial = 0, fixed = TRUE)))
  precision <- list(initial = log(z$prec), fixed = !estimate)
  control <- list(strategy = "gaussian")
  if (estimate || !is.null(lincomb)) {
    precision$prior <- "loggamma"
    precision$param <- c(2, .32)
    control <- list(strategy = "gaussian", int.strategy = "grid", dz = .5, diff.logdens = 6)
  }
  inla(formula, data = list(y = z$y, id = seq_len(nrow(Q))),
       family = "gaussian", lincomb = lincomb,
       control.family = list(hyper = list(prec = precision)),
       control.predictor = list(A = z$O, compute = FALSE),
       control.compute = list(mlik = TRUE, return.marginals = marginals),
       control.inla = control, inla.mode = "compact", num.threads = "1:1", safe = FALSE)
}

field_mean <- function(out, z) {
  coefficients <- matrix(out$summary.random$id$mean, ncol = 12)
  as.numeric(tcrossprod(coefficients, z$F))
}

gonative <- function(z) {
  out <- gaussian_fit(z)
  list(x = field_mean(out, z),
       sd = out$summary.random$id$sd, ll = out$mlik[1] + z$const + z$half_ld, time = out$cpu.used, mlik = out$mlik)
}
timed_inla <- function(sides = c(12, 23, 34), reps = 5L) {
  rows <- list()
  if (packageVersion("INLA") != "25.10.19")
    warning("Check the generic0 normalizing constant and compact-mode settings for this version.")
  for (side in sides) {
    d <- california(side)
    target <- fit(prepare(d, "joint"), qplan)
    v <- qplan$sigma^2; n <- d$g$n
    for (rr in 0:reps) {
      set.seed(67100 + side * 10 + rr)
      methods <- sample(c("calendar", "rotate", "split"))
      for (h in methods) {
        gc(FALSE)
        start <- tick()
        z <- problem(d, qplan, h)
        built <- tick()
        f <- gonative(z)
        end <- tick()
        # Verify the posterior operator, score and mean outside the timer.
        H <- forceSymmetric(z$Q + crossprod(z$O) / v)
        rhs <- as.numeric(crossprod(z$O, z$y)) / v
        xt <- as.numeric(matrix(f$x, n, 12) %*% z$F)
        residual <- norm2(as.numeric(H %*% xt) - rhs) / norm2(rhs)
        err <- relerr(f$x, as.numeric(target$x))
        dll <- abs(f$ll - target$ll)
        row <- data.frame(side = side, rep = rr, order = match(h, methods), method = h, rows = length(z$y),
          nnz_design = nnzero(z$O), nnz_prior = nnzero(z$Q), nnz_H = nnzero(H),
          setup_ms = built - start, call_ms = end - built, elapsed_ms = end - start,
          pre_ms = 1000 * unname(f$time["Pre"]), running_ms = 1000 * unname(f$time["Running"]),
          post_ms = 1000 * unname(f$time["Post"]), raw_mlik = f$mlik[1], constant = z$const,
          half_logdet_Q = z$half_ld, loglik = f$ll, reference = target$ll, abs_ll = dll,
          relative_mean = err, residual = residual, INLA = as.character(packageVersion("INLA")))
        rows[[length(rows) + 1]] <- row
        cat(side, rr, h, round(row$elapsed_ms), round(row$running_ms), dll, err, residual, "\n")
        write_table(do.call(rbind, rows), "inla_compare")
        stopifnot(is.finite(f$ll), err < 1e-7, residual < 1e-6, dll < 1e-4)
      }
    }
  }
  capture.output(sessionInfo(), file = "results/inla_session.txt")
}

# Full Gaussian likelihood for unknown precision

# Restore integer multiplicities and the residual sum of squares S.
# The balanced rows are ordered by frequency, then station. Residual
# rows follow the nonzero entries of N-b in column-major order.
expand_gaussian <- function(z, N, b, ss) {
  T <- ncol(N)
  e <- N - b
  k <- which(b > 0)
  copies <- c(rep(b[k], T), e[e > 0])
  stopifnot(length(b) == nrow(N), all(b >= 0), all(e >= 0), all(copies == floor(copies)),
            length(copies) == length(z$y), sum(copies) == sum(N))
  j <- rep(seq_along(copies), copies)
  v <- numeric(length(j))
  S <- ss - sum(z$y^2)
  tol <- 256 * .Machine$double.eps * max(1, abs(ss))
  stopifnot(S >= -tol)
  S <- max(0, S)
  last <- cumsum(copies)[copies >= 2]
  if (length(last)) {
    # Use differences of repeated rows when available.
    v[last] <- sqrt(S / (2 * length(last)))
    v[last - 1L] <- -sqrt(S / (2 * length(last)))
  } else if (any(N > 1L)) {
    # Every weight is one. The two copies of a cell can be split
    # between the Fourier block and an ordinary observation.
    f <- which(N > 1L)[1L]
    i <- (f - 1L) %% nrow(N) + 1L
    t <- (f - 1L) %/% nrow(N) + 1L
    stopifnot(N[f] == 2L, b[i] == 1, e[f] == 1)
    v[match(i, k) + length(k) * (seq_len(T) - 1L)] <- sqrt(S / 2) * z$F[t, ]
    v[T * length(k) + match(f, which(e > 0))] <- -sqrt(S / 2)
  } else stopifnot(S <= tol)
  z$y <- z$y[j] / sqrt(copies[j]) + v
  z$O <- Diagonal(x = 1 / sqrt(copies[j])) %*% z$O[j, , drop = FALSE]
  stopifnot(abs(sum(z$y^2) - ss) <= max(tol, 1e-10))
  z
}

# Integrating over observation precision

# Integrate the Gaussian noise precision in R-INLA with the prior field fixed.
augmented <- function(d, par, route) {
  z <- problem(d, par, route)
  b <- if (route == "split") apply(d$N, 1, min) else numeric(d$s)
  stopifnot(sum(d$N) == d$n)
  expand_gaussian(z, d$N, b, d$ss)
}
integrated <- function(z, curve = FALSE) {
  out <- gaussian_fit(z, estimate = TRUE, marginals = curve)
  if (curve) return(out$marginals.hyperpar[[1]])
  list(x = field_mean(out, z),
       precision = out$summary.hyperpar[1, "mean"], sd = out$summary.hyperpar[1, "sd"],
       timing = out$cpu.used)
}
# Trapezoidal quadrature on log precision, including its Jacobian.
quadrature <- function(d, step = .005, curve = FALSE) {
  z <- prepare(d, "station")
  cache <- new.env(parent = emptyenv())
  l <- seq(log(3), log(3) + 1.2, by = step)
  f <- lapply(l, function(u) {
    p <- qplan
    p$sigma <- exp(-u / 2)
    a <- fit(z, p, cache)
    c(a$ll + dgamma(exp(u), shape = 2, rate = .32, log = TRUE) + u, as.numeric(a$x))
  })
  A <- do.call(cbind, f)
  w <- exp(A[1, ] - max(A[1, ]))
  stopifnot(max(w[c(1, length(l))]) < 1e-20)
  w[c(1, length(l))] <- w[c(1, length(l))] / 2
  w <- w / sum(w)
  if (curve) return(cbind(x = exp(l), y = w / (step * exp(l))))
  m <- sum(exp(l) * w)
  list(x = as.numeric(A[-1, ] %*% w), precision = m, sd = sqrt(sum(w * (exp(l) - m)^2)))
}
test_precision <- function(sides = c(23, 34), reps = 3L) {
  rows <- list()
  for (side in sides) {
    d <- california(side)
    target <- quadrature(d)
    coarse <- quadrature(d, .01)
    qdiff <- max(abs(coarse$precision - target$precision), abs(coarse$sd - target$sd),
                 relerr(coarse$x, target$x))
    cat(side, target$precision, target$sd, qdiff, "\n")
    stopifnot(qdiff < 1e-7)
    for (rr in 0:reps) {
      methods <- if (rr %% 2L == 1L) c("calendar", "split") else c("split", "calendar")
      pair <- list()
      for (h in methods) {
        gc(FALSE)
        start <- tick()
        z <- augmented(d, qplan, h)
        a <- integrated(z)
        end <- tick()
        pair[[h]] <- a
        row <- data.frame(side = side, rep = rr, order = match(h, methods), method = h, rows = length(z$y),
          nnz_design = nnzero(z$O), elapsed_ms = end - start, running_ms = unname(a$timing["Running"]) * 1000,
          mean_prec = a$precision, sd_prec = a$sd, ref_mean = target$precision, ref_sd = target$sd,
          relative_field = relerr(a$x, target$x), quad_diff = qdiff)
        print(row)
        stopifnot(abs(a$precision - target$precision) < .05, abs(a$sd - target$sd) < .02,
                  row$relative_field < .005)
        rows[[length(rows) + 1]] <- row
      }
      drel <- relerr(pair$split$x, pair$calendar$x)
      for (k in (length(rows) - 1):length(rows)) rows[[k]]$pair_field <- drel
      write_table(do.call(rbind, rows), "inla_precision")
    }
  }
}

# Marginal intervals for held-out cells

# Request the same marginal summaries of calendar-month fields from both fits.
target_fit <- function(d, h, mix = TRUE, idx = which(!is.na(d$test))) {
  start <- tick()
  z <- if (mix) augmented(d, qplan, h) else problem(d, qplan, h)
  A <- kronecker(Matrix(z$F, sparse = TRUE), d$A)[idx, , drop = FALSE]
  lc <- inla.make.lincombs(id = drop0(A))
  out <- gaussian_fit(z, estimate = mix, lincomb = lc)
  m <- out$summary.lincomb.derived
  stopifnot(nrow(m) == length(idx), setequal(rownames(m), names(lc)))
  m <- m[match(names(lc), rownames(m)), c("mean", "sd", "0.025quant", "0.5quant", "0.975quant")]
  m[, -2] <- 2 + m[, -2]
  names(m) <- c("mean", "sd", "lo", "median", "hi")
  stopifnot(all(is.finite(as.matrix(m))), all(m$sd > 0))
  list(summary = m, ms = tick() - start)
}
interval_run <- function(side = 23L, reps = 3L) {
  d <- california(side)
  pos <- which(!is.na(d$test), arr.ind = TRUE)
  saved <- times <- list()
  for (mix in c(FALSE, TRUE)) for (rr in 0:reps) {
    for (h in if (rr %% 2 == 1) c("calendar", "split") else c("split", "calendar")) {
      gc(FALSE)
      res <- target_fit(d, h, mix)
      key <- data.frame(mix = mix, rep = rr, method = h, elapsed_ms = res$ms)
      print(key)
      times[[length(times) + 1]] <- key
      saved[[length(saved) + 1]] <- data.frame(mix = mix, rep = rr, method = h, site = pos[, 1],
                                              month = pos[, 2], res$summary, row.names = NULL)
      write_table(do.call(rbind, times), "interval_times")
      write_table(do.call(rbind, saved), "intervals")
    }
  }
}

# Joint integration over four hyperparameters

compile_prior <- function(file = "code/season.c") {
  dir <- tempfile()
  dir.create(dir)
  # cgeneric.h includes omp.h for optional thread macros. We use none.
  file.create(file.path(dir, "omp.h"))
  lib <- file.path(dir, "season.so")
  rc <- system2(Sys.getenv("CC", "cc"), c(
    "-O3", "-fPIC",
    if (Sys.info()[["sysname"]] == "Darwin") "-dynamiclib" else "-shared",
    paste0("-I", shQuote(dir)), paste0("-I", shQuote(system.file("include", package = "INLA"))),
    file, "-o", shQuote(lib), "-lm"
  ))
  stopifnot(rc == 0)
  lib
}
m0 <- c(log(8), log(.6), 0)
s0 <- c(.8, .7, 1)
prior4 <- function(d, z, h, lib) {
  g <- d$g
  n <- g$n
  edge <- summary(triu(z$Q))
  edge <- edge[order(edge$i, edge$j), ]
  a <- (edge$i - 1L) %/% n
  b <- (edge$j - 1L) %/% n
  ij <- cbind((edge$i - 1L) %% n + 1L, (edge$j - 1L) %% n + 1L)
  i <- if (h == "calendar") ifelse(a == b, -1, -2) else c(0:5, 1:5, 6)[a + 1]
  G <- g$G
  M <- Diagonal(x = g$mass)
  E <- G %*% Diagonal(x = 1 / g$mass) %*% G
  edges <- cbind(edge$i - 1, edge$j - 1, i, E[ij], 2 * G[ij], M[ij])
  D <- Diagonal(x = 1 / sqrt(g$mass))
  ev <- eigen(as.matrix(D %*% G %*% D), symmetric = TRUE, only.values = TRUE)$values
  pars <- c(log(12), log(.5), atanh(.75), m0, s0, sum(log(g$mass)), ev)
  inla.cgeneric.define("inla_cgeneric_season", lib, n = 12 * n, pars = pars, edges = edges)
}
native4 <- function(d, h, lib, verbose = FALSE) {
  t0 <- tick()
  z <- augmented(d, qplan, h)
  model <- prior4(d, z, h, lib)
  form <- y ~ -1 + f(id, model = model, constr = FALSE, rankdef = 0, diagonal = 0)
  out <- inla(form,
    data = list(y = z$y, id = seq_len(nrow(z$Q))), family = "gaussian",
    control.family = list(hyper = list(prec = list(
      initial = log(6.25), fixed = FALSE,
      prior = "loggamma", param = c(2, .32)
    ))),
    control.predictor = list(A = z$O, compute = FALSE),
    control.compute = list(mlik = TRUE, return.marginals = TRUE),
    control.inla = list(strategy = "gaussian", int.strategy = "ccd"),
    verbose = verbose, inla.mode = "compact", num.threads = "1:1", safe = FALSE
  )
  x <- as.numeric(tcrossprod(matrix(out$summary.random$id$mean, ncol = 12), z$F))
  u <- out$internal.marginals.hyperpar
  print(out$summary.hyperpar)
  stopifnot(length(u) == 4, grepl("precision", names(u)[1], ignore.case = TRUE))
  fun <- list(function(x) sqrt(8) * exp(-x), exp, tanh, exp)
  tab <- do.call(rbind, lapply(1:4, function(i) {
    q <- u[[c(2, 3, 4, 1)[i]]]
    f <- fun[[i]]
    mn <- inla.emarginal(f, q)
    ci <- sort(f(inla.qmarginal(c(.025, .975), q)))
    data.frame(
      par = c("range", "amplitude", "rho", "precision")[i], mean = mn,
      sd = sqrt(inla.emarginal(function(z) f(z)^2, q) - mn^2), lo = ci[1], hi = ci[2]
    )
  }))
  dt <- tick() - t0
  list(tab = data.frame(route = h, elapsed_ms = dt, mlik = out$mlik[1], n_eval = out$misc$nfunc, tab), x = x)
}
