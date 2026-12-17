# All stages share the same pinned panel and finite-element mesh.
args <- commandArgs(TRUE)
task <- match.arg(args[1], c("meshes", "input", "export", "fit", "mixture"))

if (task == "meshes") {
  # Recreate the journal-mean vector in the internal order printed by INLA.
  # The reported means are used here as a fixed numerical reference.
  theta <- c(log(c(8.270, 124.266, 3.902, .792)), 2 * atanh(.915), log(c(2.061, .484)),
             2 * atanh(.979), log(66.67), 2 * atanh(.70), .348, -.035)
  if (file.exists("evidence/journal_theta.rds")) {
    stopifnot(max(abs(theta - readRDS("evidence/journal_theta.rds"))) < 1e-13)
  } else saveRDS(theta, "evidence/journal_theta.rds")
  for (n in c(779L, 780L)) {
    m <- readRDS(paste0("evidence/mesh", n, ".rds"))
    stopifnot(nrow(m$loc) == n, m$n == n, nrow(m$graph$tv) == 2 * n - 28,
              identical(sort(as.integer(unique(c(m$graph$tv)))), seq_len(n)))
    cat(n, "vertices,", nrow(m$graph$tv), "triangles\n")
  }
  quit(save = "no")
}

if (task == "export") {
  # Input for the independent Laplace mode check. Only the saved, unchanged
  # training and validation stacks and a frozen mesh are read.
  suppressPackageStartupMessages(library(INLA))
  v <- Sys.getenv("GEOM", "779")
  where <- if (v == "779") "validation" else file.path("validation", v)
  dir.create(where, recursive = TRUE, showWarnings = FALSE)
  mesh <- readRDS(paste0("evidence/mesh", v, ".rds"))
  e <- readRDS(file.path(Sys.getenv("M3_INPUT", paste0("results/input", v)), "input.rds"))
  stopifnot(identical(mesh$loc, e$coordinates), identical(mesh$graph$tv, e$triangles))
  d <- read.csv("Joint-PM-Ozone/airdata.csv")
  coor <- as.matrix(d[c("longitude", "latitude")])
  sites <- unique(coor)
  i <- match(paste(coor[, 1], coor[, 2]), paste(sites[, 1], sites[, 2]))
  stopifnot(nrow(sites) == 181, all(sites[i, ] == coor))
  B <- inla.spde.make.A(mesh, sites)
  fe <- fmesher::fm_fem(mesh, order = 2)
  D <- Diagonal(x = 1 / sqrt(diag(fe$c0)))
  ed <- eigen(as.matrix(D %*% fe$g1 %*% D), symmetric = TRUE)
  V <- as.matrix(B %*% D %*% ed$vectors)
  key <- c("Tmax", "Precipitation", "Surface_pressure", "Wind", "Burnt_area", "Extreme_drought", "GDP", "Pop")
  X <- sapply(key, function(n) {
    val <- e$dat[[paste0(n, "_pm")]]
    ix <- which(!is.na(val))
    stopifnot(identical(sort(as.integer(e$dat$Id_pm[ix])), seq_len(nrow(d))))
    val[ix[order(e$dat$Id_pm[ix])]]
  })
  a <- data.frame(row = 1:nrow(d), site = i, year = d$year, month = d$month, pm = log(d$pm), oz = log(d$ozone), X)
  stopifnot(identical(a$pm[d$year < 2021], e$obs[[1]]), identical(a$oz[d$year < 2021], e$obs[[2]]))
  write.csv(a, file.path(where, "data.csv"), row.names = FALSE)
  write.csv(data.frame(ev = ed$values, t(V)), file.path(where, "basis.csv"), row.names = FALSE)
  write.csv(as.matrix(tcrossprod(B)), file.path(where, "copy.csv"), row.names = FALSE)
  quit(save = "no")
}

if (task == "mixture") {
  # Combine conditional means and variances with a given discrete posterior.
  # The solver also applies density filtering and marginal interpolation.
  # These two calculations are kept separate.
  args <- args[-1]
  check_only <- "--verify" %in% args
  args <- setdiff(args, "--verify")
  readtab <- function(path) {
    if (file.exists(path)) return(read.csv(path, check.names = FALSE))
    con <- gzfile(paste0(path, ".gz"), "rt")
    on.exit(close(con))
    read.csv(con, check.names = FALSE)
  }
  tab <- function(r, path) {
    if (check_only) {
      old <- readtab(path)
      stopifnot(isTRUE(all.equal(old, r, tolerance = 1.e-9, check.attributes = FALSE)))
    } else write.csv(r, path, row.names = FALSE)
  }
  check <- function(label) {
    d <- file.path("results", label)
    z <- readRDS(file.path(d, "heldout_by_node.rds"))
    h <- readtab(file.path(d, "executed.csv"))
    beta <- readtab(file.path(d, "by_node.csv"))
    a <- readtab(file.path(d, "fixed.csv"))
    y <- readtab(file.path(d, "predictions.csv"))
    y <- y[z$rows, ]
    stopifnot(length(z$rows) == 2801L, all(grepl("val", y$tag)), all(is.finite(y$y)),
      all(z$col == c("mean", "variance")), all(is.finite(z$mean)), all(z$scale >= 0),
      ncol(z$mean) == nrow(h), all(names(beta) == a$term), all(is.finite(as.matrix(beta))))
    mix <- function(w, v = w) {
      w <- w / sum(w)
      v <- v / sum(v)
      mu <- drop(z$mean %*% w)
      va <- drop((z$scale + (z$mean - mu)^2) %*% w)
      b <- drop(crossprod(v, as.matrix(beta)))
      list(mu = mu, sd = sqrt(va), beta = b)
    }
    gap <- function(x, u) c(mean = max(abs(x$mu - u$mu)), sd = max(abs(x$sd - u$sd)), fixed = max(abs(x$beta - u$beta)))
    native <- list(mu = y$mean, sd = y$sd, beta = a$mean)
    full <- mix(h$weight)
    screen <- mix(h$predictor, h$latent)
    flat <- mix(rep(1, nrow(h)))
    b <- rbind(gap(native, full), gap(native, screen), gap(native, flat))
    tab(data.frame(type = c("supplied", "screened", "equal"), b), file.path(d, "mixture_check.csv"))
    ord <- order(h$original_index)
    stopifnot(identical(h$original_index[ord], seq_len(nrow(h)) - 1L))
    list(full = full, screen = screen, native = native, mu = z$mean[, ord], sd = sqrt(z$scale[, ord]),
             beta = as.matrix(beta)[ord, ], row = z$rows, y = y$y, tag = y$tag, gap = gap)
  }
  for (tag in args) {
    x <- check(paste0(tag, "_original"))
    y <- check(paste0(tag, "_aligned"))
    stopifnot(identical(x$row, y$row), identical(x$tag, y$tag), identical(x$y, y$y))
    values <- rbind(x$gap(x, y), x$gap(x$full, y$full), x$gap(x$screen, y$screen), x$gap(x$native, y$native))
    info <- data.frame(type = c("conditional", "supplied", "screened", "native"), values)
    print(info)
    tab(info, file.path("summaries", tag, "agreement.csv"))
    score <- function(m) {
      do.call(rbind, lapply(unique(x$tag), function(t) {
        i <- x$tag == t
        data.frame(tag = t, n = sum(i), rmse = sqrt(mean((x$y[i] - m$mu[i])^2)), cor = cor(x$y[i], m$mu[i]))
      }))
    }
    tab(rbind(data.frame(method = "original", score(x$full)), data.frame(method = "aligned", score(y$full))),
         file.path("summaries", tag, "all_nodes_scores.csv"))
  }
  quit(save = "no")
}

# Build both likelihood stacks from the published R expressions

# The checkout is read only. Evaluate the archived R expressions by line number.
suppressPackageStartupMessages({
  library(INLA)
  library(sp)
})
clock <- function() as.numeric(proc.time()[3L])
start <- clock()
root <- normalizePath(".")
getenv <- function(k, d = "") Sys.getenv(k, unset = d)
repo <- normalizePath(getenv("M3_REPO", "Joint-PM-Ozone"))
out <- normalizePath(getenv("M3_OUT", "results"), mustWork = FALSE)
dir.create(out, recursive = TRUE, showWarnings = FALSE)
to <- function(name) file.path(out, name)
threads <- getenv("M3_THREADS", "6:1")
inla.setOption(num.threads = threads)
assign("enable.model.likelihood.gev", TRUE, envir = inla.get.inlaEnv())
set.seed(671)
options(warn = 1, width = 168)
src <- readLines(file.path(repo, "Spatiotemporal_modeling.R"))
at <- function(s) {
  i <- grep(s, src)
  stopifnot(length(i) == 1L)
  i
}
run.lines <- function(i, j = i) eval(parse(text = src[i:j]), envir = parent.frame())
stopifnot(at("^d <- read.csv") == 28L, at("^mesh <-") == 88L)
setwd(repo)
run.lines(28, 52)
setwd(root)
d$pm_mean <- d$pm
d$o_max <- d$ozone
mf <- getenv("M3_MESH")
run.lines(80, 86)
if (nzchar(mf)) {
  mesh <- readRDS(mf)
  if (!inherits(mesh, "fm_mesh_2d") && packageVersion("fmesher") >= "0.4.0") {
    newmesh <- fmesher::fm_as_mesh_2d(mesh)
    stopifnot(identical(mesh$loc, newmesh$loc), identical(mesh$graph$tv, newmesh$graph$tv))
    mesh <- newmesh
  }
} else {
  run.lines(87, 91)
}
run.lines(99, 115)
run.lines(126, 230)
joinexpr <- parse(text = src[271])[[1L]]
stopifnot(identical(as.character(joinexpr[[3]][[6]]), "stack_pm_pred"), identical(as.character(joinexpr[[3]][[7]]), "stack_oz_pred"))
joinexpr[[3]] <- as.call(as.list(joinexpr[[3]])[1:5])
eval(joinexpr)
run.lines(274, 283)
run.lines(at("^formula_m3 <-"), at("^model3 <-") - 1)
call3 <- parse(text = src[at("^model3 <-"):(at("^summary\\(model3") - 1)])[[1]][[3]]
A <- inla.stack.A(stack)
dat <- inla.stack.data(stack)
ii <- is.finite(dat$s_oz)
ii0 <- is.finite(dat$s_pm)
tags <- c("pm_mean.train", "Ozone.train", "pm_mean.val", "Ozone.val")
obs <- list(d$log_pm_mean[index_pm], d$log_oz_max[index_oz], d$log_pm_mean[index_val_pm], d$log_oz_max[index_val_oz])
ids <- lapply(tags, function(tag) inla.stack.index(stack, tag)$data)
stopifnot(
  identical(as.integer(sort(unlist(ids))), seq_len(nrow(A))), length(index_pm) == 8688, length(index_val_pm) == 2172,
  identical(as.vector(dat$y[ids[[1]], 1]), obs[[1]]), identical(as.vector(dat$y[ids[[2]], 2]), obs[[2]]),
  all(is.na(dat$y[unlist(ids[3:4]), ])), all(is.na(dat$y[ids[[1]], 2])), all(is.na(dat$y[ids[[2]], 1]))
)
design <- list(coordinates = unname(mesh$loc), triangles = unname(mesh$graph$tv), A = A, dat = dat, obs = obs)
saveRDS(design, to("input.rds"), compress = FALSE, version = 3)
saveRDS(mesh, to("mesh.rds"))
cat("INLA", as.character(packageVersion("INLA")), "fmesher", as.character(packageVersion("fmesher")), "threads", threads, "\n")
cat("N", nrow(d), "mesh", mesh$n, "triangles", nrow(mesh$graph$tv), "A", dim(A), "ranges", range(dat$s_oz[ii]), range(dat$s_oz.group[ii]), "observed", sapply(obs, function(y) sum(is.finite(y))), "\n")
print(table(dat$s_oz.group[ii]))
print(formula_m3)
print(call3)
cat("preparation", clock() - start, "\n")

if (task == "input") quit(save = "no")

# Fit and summarize the requested representation

strategy <- getenv("M3_METHOD", "original")
matched <- getenv("M3_MATCH", "0") == "1"
# With the monthly design, the ozone copy uses the matching month.
if (matched) {
  change <- function(z) {
    if (!is.call(z)) return(z)
    if (identical(z[[1L]], quote(f)) && identical(z[[2L]], quote(s_oz))) {
      stopifnot(identical(z$copy, "s_pm"), is.null(z$group))
      z$group <- quote(s_oz.group)
      return(z)
    }
    as.call(lapply(as.list(z), change))
  }
  formula_m3 <- as.formula(change(formula_m3))
  stopifnot("s_oz.group" %in% all.vars(formula_m3))
}
# The untimed 780-vertex correction check centered ozone at four.
diagnostic <- Sys.getenv("M3_DIAGNOSTIC") == "1"
if (diagnostic) {
  dat$y[, 2] <- dat$y[, 2] - 4
  call3$data <- quote(dat)
  call3$control.fixed <- list(mean = list(Intercept_oz = -4, default = 0))
}
if (strategy != "original") {
  # Retain all 21,720 predictors and both finite-precision R-INLA copies.
  # The same orthonormal transformation is used on the source and copy.
  stopifnot(strategy %in% c("projected", "aligned"))
  t_project <- clock()
  compile_model <- function() {
    tmp <- tempfile()
    dir.create(tmp)
    file.create(file.path(tmp, "omp.h"))
    dest <- file.path(tmp, "space.so")
    mac <- Sys.info()[["sysname"]] == "Darwin"
    args <- c(
      "-O3", "-fPIC", if (mac) "-dynamiclib" else "-shared",
      paste0("-I", shQuote(tmp)), paste0("-I", shQuote(system.file("include", package = "INLA"))),
      "code/space.c", "-o", shQuote(dest), if (mac) c("-framework", "Accelerate") else c("-llapack", "-lblas"), "-lm"
    )
    stopifnot(system2(Sys.getenv("CC", "cc"), args) == 0L)
    dest
  }
  lib <- compile_model()
  At <- inla.spde.make.A(mesh, as.matrix(unique(coor)))
  # R-INLA selects a version-dependent subset of coordinates for each
  # group in this five-effect, 12-month model. We validate every index in
  # the verbose log. A different version or model requires a new check.
  per_group <- switch(as.character(packageVersion("INLA")),
    "25.10.19" = 17L,
    "23.4.24" = 30L,
    NA_integer_
  )
  if (strategy == "aligned" && is.na(per_group)) stop("Calibrate the VB indices for this INLA version.")
  vb_idx <- function(n) {
    stride <- n %/% per_group
    1L + stride %/% 2L + stride * (seq_len(per_group) - 1L)
  }
  orth_rows <- function(B) {
    z <- qr(t(as.matrix(B)), LAPACK = TRUE)
    d <- abs(diag(qr.R(z)))
    rr <- sum(d > max(dim(B)) * .Machine$double.eps * max(d))
    t(qr.Q(z)[, seq_len(rr), drop = FALSE])
  }
  B0 <- as.matrix(At)
  U <- orth_rows(B0)
  rank0 <- nrow(U)
  if (strategy == "aligned") {
    anchor <- vb_idx(mesh$n)
    B0[, anchor] <- 0
    R <- orth_rows(B0)
    R[, anchor] <- 0
    U <- matrix(0, nrow(R) + length(anchor), mesh$n)
    position <- vb_idx(nrow(U))
    U[cbind(position, anchor)] <- 1
    U[-position, ] <- R
    write.csv(data.frame(mesh = anchor, projected = position), to("anchors.csv"), row.names = FALSE)
  }
  r <- nrow(U)
  errB <- max(abs(At - (At %*% t(U)) %*% U))
  errU <- max(abs(tcrossprod(U) - diag(r)))
  stopifnot(errB < 1.e-12, errU < 1.e-12)
  fe <- inla.mesh.fem(mesh, order = 2)
  D <- Diagonal(x = 1 / sqrt(diag(fe$c0)))
  ed <- eigen(as.matrix(D %*% fe$g1 %*% D), symmetric = TRUE)
  V <- as.matrix(U %*% D %*% ed$vectors)
  pars <- c(mesh$n, vapply(spde$f$hyper.default[1:2], function(k) k$initial, 0.), ed$values, as.numeric(V))
  red <- inla.cgeneric.define("inla_cgeneric_reduced", lib, n = r, parameters = unname(pars))
  # Map only columns carrying the fields. Keep the fixed effects and years intact.
  sel <- which(!ii & !ii0)
  stopifnot(
    !any(ii & ii0), all(dat$s_oz[ii] == dat$s_oz2[ii]),
    all(dat$s_oz.group[ii] == dat$s_oz2.group[ii])
  )
  proj <- kronecker(Diagonal(12), Matrix(t(U), sparse = TRUE))
  project <- function(k) {
    a <- dat[[k]]
    g <- dat[[paste0(k, ".group")]]
    h <- which(is.finite(a))
    id <- a[h] + (g[h] - 1L) * mesh$n
    f <- A[, h] %*% proj[id, ]
    drop0(f, tol = 1.e-14)
  }
  pmA <- project("s_pm")
  ozA <- project("s_oz")
  Ar <- cbind(pmA, ozA, A[, sel])
  empty <- rep(NA_integer_, 24L * r)
  dr <- lapply(dat[setdiff(names(dat), "y")], function(v) c(empty, v[sel]))
  dr$y <- dat$y
  for (nm in c("s_pm", "s_oz", "s_oz2")) {
    h <- seq_len(12L * r) + if (nm == "s_pm") 0L else 12L * r
    dr[[nm]][h] <- rep(seq_len(r), 12)
    dr[[paste0(nm, ".group")]][h] <- rep(seq_len(12), each = r)
  }
  # Verify that a back transformation of the design recovers each mesh weight.
  invert <- function(k, Z) {
    a <- dat[[k]]
    g <- dat[[paste0(k, ".group")]]
    h <- which(is.finite(a))
    id <- a[h] + (g[h] - 1L) * mesh$n
    T0 <- sparseMatrix(i = id, j = h, x = 1, dims = c(12L * mesh$n, ncol(A)))
    max(abs(Z %*% t(proj) - A %*% t(T0)))
  }
  errAP <- invert("s_pm", pmA)
  errAO <- invert("s_oz", ozA)
  stopifnot(max(errAP, errAO) < 1e-11, identical(dr$y, dat$y), nrow(Ar) == nrow(A))
  formula_m3 <- as.formula(do.call(substitute, list(formula_m3, list(spde = quote(red)))))
  call3$data <- quote(dr)
  call3$control.predictor$A <- quote(Ar)
  diagout <- data.frame(verts = mesh$n, sites = nrow(At), rank0 = rank0, r = r, errU, errB, errAP, errAO, projection = clock() - t_project)
  print(diagout)
  write.csv(diagout, to("projection.csv"), row.names = FALSE)
  saveRDS(U, to("rotation.rds"))
}
if (nzchar(getenv("M3_MODE"))) {
  path <- getenv("M3_MODE")
  theta <- if (grepl("[.]txt$", path)) scan(path, quiet = TRUE) else readRDS(path)
  stopifnot(length(theta) == 12L, all(is.finite(theta)))
  if (!diagnostic && strategy != "original" && getenv("M3_FIXED", "0") == "1") {
    fixedfield <- function(h) {
      prm <- pars
      prm[1:3] <- c(-mesh$n, h)
      inla.cgeneric.define("inla_cgeneric_reduced", lib, n = r, parameters = unname(prm))
    }
    red <- fixedfield(theta[3:4])
    red2 <- fixedfield(theta[6:7])
    change2 <- function(z) {
      if (!is.call(z)) return(z)
      if (identical(z[[1]], quote(f)) && identical(z[[2]], quote(s_oz2))) {
        stopifnot(identical(z$model, quote(red)))
        z$model <- quote(red2)
        return(z)
      }
      as.call(lapply(as.list(z), change2))
    }
    formula_m3 <- as.formula(change2(formula_m3))
    theta <- theta[-c(3, 4, 6, 7)]
  }
  call3$control.mode <- list(theta = theta, restart = getenv("M3_RESTART", "0") == "1", fixed = getenv("M3_FIXED", "0") == "1")
}
if (!diagnostic) {
  mat <- if (strategy == "original") A else Ar
  values <- if (strategy == "original") dat else dr
  dimx <- if (strategy == "original") mesh$n else r
  start_pred <- ifelse(is.finite(values$Intercept_oz), 4, ifelse(is.finite(values$Intercept_pm), 2, 0))
  a0 <- as.vector(mat %*% start_pred)
  stopifnot(max(abs(a0[unlist(ids[c(2, 4)])] - (4))) < 1.e-10, max(abs(a0[unlist(ids[c(1, 3)])] - 2)) < 1.e-10)
  x0 <- c(a0, start_pred, rep(0, 36L * dimx + 10L), 2, 4, rep(0, 16))
  if (is.null(call3$control.mode)) call3$control.mode <- list(restart = TRUE)
  call3$control.mode <- as.call(c(list(quote(list)), call3$control.mode, list(x = quote(x0))))
}
if (nzchar(getenv("M3_DESIGN"))) {
  stopifnot(is.null(call3$control.inla), nzchar(getenv("M3_MODE")),
     getenv("M3_FIXED", "0") == "0", getenv("M3_RESTART", "0") == "0")
  rule <- read.csv(getenv("M3_DESIGN"))
  stopifnot(identical(names(rule), c(paste0("theta", seq_len(12)), "weight")),
     all(is.finite(as.matrix(rule))), all(rule$weight > 0), abs(sum(rule$weight) - 1) < 1e-8)
  # Expert weights are the supplied posterior masses. The package's
  # own local univariate hyperparameter interpolants are not used here.
  call3$control.inla <- list(int.strategy = "user.expert", int.design = as.matrix(rule),
     force.diagonal = TRUE, skip.configurations = FALSE)
  # In 25.10.19, inla.core.safe retries *any* non-unit diagonal
  # hyperparameter covariance, including one requested deliberately.
  # Keep the native expert call single-pass. Verify the curvature and
  # the supplied nodes independently instead of accepting any retry.
  call3$safe <- FALSE
  file.copy(getenv("M3_DESIGN"), to("design.csv"))
}
writeLines(deparse(call3), to("call.txt"))
prep <- clock() - start
cat("Start", format(Sys.time(), tz = "UTC"), strategy, matched, prep, "seconds\n")
flush.console()
t1 <- clock()
model3 <- eval(call3)
t2 <- clock()
if (nzchar(getenv("M3_DESIGN"))) {
  V <- model3$misc$cov.intern
  stopifnot(nrow(V) == 12L, ncol(V) == 12L, all(is.finite(V)), all(diag(V) > 0),
      all(V[upper.tri(V)] == 0), length(model3$misc$configs$config) == nrow(rule))
}
cat("End", format(Sys.time(), tz = "UTC"), "seconds", t2 - t1, "\n")
if (diagnostic) {
  cols <- c("mean", "0.025quant", "0.5quant", "0.975quant", "mode")
  rows <- unlist(ids[c(2, 4)])
  z <- model3$summary.linear.predictor
  z[rows, cols] <- z[rows, cols] + 4
  model3$summary.linear.predictor <- z
  model3$summary.fixed["Intercept_oz", cols] <- model3$summary.fixed["Intercept_oz", cols] + 4
}
print(model3$summary.hyperpar)
print(model3$summary.fixed)
print(model3$cpu.used)
print(model3$mode$theta)
print(names(model3$summary.random))
print(names(model3$misc))
write_csv <- function(x, n) write.csv(x, to(paste0(n, ".csv")), row.names = FALSE)
tab <- function(m, n) write_csv(data.frame(term = rownames(m), m, check.names = FALSE), n)
tab(model3$summary.hyperpar, "hyper")
tab(model3$summary.fixed, "fixed")
saveRDS(model3$mode$theta, to("theta.rds"))
saveRDS(model3$misc$cov.intern, to("cov.rds"))
saveRDS(list(theta = model3$mode$theta, latent = model3$mode$x), to("mode.rds"))
saveRDS(model3$marginals.hyperpar, to("marginals.rds"))
saveRDS(model3$misc$configs$contents, to("contents.rds"))
saveRDS(model3$summary.random, to("random.rds"))
saveRDS(model3$cpo, to("cpo.rds"))
saveRDS(model3$summary.linear.predictor, to("predictor.rds"))
if (strategy != "original" && exists("restore")) restore()
run.lines(at("^validation1 = list"), at('^validation4\\$cor') + 1L)
scores <- do.call(rbind, lapply(1:4, function(j) {
 v <- get(paste0("validation", j))
 pred <- model3$summary.linear.predictor[ids[[j]], "mean"]
 ok <- is.finite(obs[[j]])
 stopifnot(abs(v$rmse - sqrt(mean((obs[[j]][ok] - pred[ok])^2))) < 1e-10,
 abs(v$cor - cor(obs[[j]][ok], pred[ok])) < 1e-10)
 data.frame(tag = tags[j], n = sum(ok), rmse = v$rmse, cor = v$cor)
}))
print(scores)
write_csv(scores, "scores")
write_csv(do.call(rbind, lapply(1:4, function(j) {
 index = if (j %% 2L == 1L) if (j == 1L) index_pm else index_val_pm else if (j == 2L) index_oz else index_val_oz
 data.frame(tag = tags[j], row = index, y = obs[[j]], model3$summary.linear.predictor[ids[[j]], , drop = FALSE], check.names = FALSE)
})), "predictions")
tm <- data.frame(version = as.character(packageVersion("INLA")), method = strategy, source = "may", matched = matched, shift = 4 * diagnostic,
   mesh = mesh$n, threads = threads, setup = prep, inla = t2 - t1, through_fit = t2 - start, elapsed = clock() - start,
   neval = if (is.null(model3$misc$nfunc)) NA_real_ else model3$misc$nfunc, integration = length(model3$misc$configs$config),
   dic = model3$dic$dic, waic = model3$waic$waic, mlik = as.numeric(model3$mlik[1]), cpo.fails = sum(model3$cpo$failure != 0, na.rm = TRUE))
print(tm)
write_csv(tm, "timing")
capture.output(sessionInfo(), file = to("session.txt"))
# Save summaries of the integration in the solver's internal coordinates.
# The original SPDE reports natural units at the user level. A cgeneric
# callback reports its two logarithms, so user-scale rows cannot be subtracted.
cfg <- model3$misc$configs$config
if (length(cfg) > 0L && length(cfg[[1L]]$theta) > 0L) {
  nodes <- do.call(rbind, lapply(cfg, function(z)
    c(unname(z$theta), adjusted = z$log.posterior, raw = z$log.posterior.orig)))
  colnames(nodes)[seq_along(cfg[[1L]]$theta)] <- paste0("theta", seq_along(cfg[[1L]]$theta))
  write_csv(as.data.frame(nodes), "nodes")
}
saveRDS(model3$misc[c("nfunc", "mode.status", "warnings", "opt.trace", "theta.mode",
 "stdev.corr.negative", "stdev.corr.positive", "eig.values", "cov.intern")], to("information.rds"))
ih <- model3$internal.summary.hyperpar
if (!is.null(ih) && nrow(ih) > 0L) tab(ih, "internal_hyper")
mh <- model3$internal.marginals.hyperpar
if (length(mh) > 0L) {
  saveRDS(mh, to("internal_marginals.rds"))
  # Summarize on a common natural scale using the same quadrature on
  # both sides. Transform the support when computing moments/quantiles.
  if (length(mh) == 12L && getenv("M3_FIXED", "0") != "1" && !nzchar(getenv("M3_DESIGN"))) {
    keys <- c("tau_pm", "tau_o", "range_pm", "sigma_pm", "rho_pm", "range_o",
        "sigma_o", "rho_o", "tau_y", "rho_y", "gamma5", "gamma4")
    common <- do.call(rbind, lapply(seq_along(mh), function(k) {
      g <- if (k %in% c(5L, 8L, 10L)) function(x) tanh(x / 2) else if (k <= 9L) exp else identity
      # Integrate the nonlinear transformation inside the expectation.
      m <- mh[[k]]
      z <- inla.emarginal(g, m)
      v <- inla.emarginal(function(x) (g(x) - z)^2, m)
      prob <- g(inla.qmarginal(c(.025, .5, .975), m))
      data.frame(term = keys[k], mean = z, sd = sqrt(v), lo = prob[1], median = prob[2], hi = prob[3])
    }))
    colnames(common)[4:6] <- c("0.025quant", "0.5quant", "0.975quant")
    write_csv(common, "natural")
  }
}
if (!is.null(model3$mode$theta)) write_csv(data.frame(theta = as.numeric(model3$mode$theta)), "mode")
cpo <- model3$cpo
if (length(cpo$cpo)) {
  write_csv(data.frame(cpo = as.numeric(cpo$cpo), failure = as.numeric(cpo$failure),
                       pit = as.numeric(cpo$pit)), "cpo")
}
# Store the 2,801 held-out conditional predictor summaries. No response
# values enter the integration rule. The retained rows just have y known.
if (length(cfg) > 1L && nrow(cfg[[1L]]$APredictor) == 21720L) {
  val <- unlist(lapply(3:4, function(k) ids[[k]][is.finite(obs[[k]])]))
  stopifnot(length(val) == 2801L)
  B <- do.call(cbind, lapply(cfg, function(z) z$APredictor[val, 1]))
  S <- do.call(cbind, lapply(cfg, function(z) z$APredictor[val, 2]))
  colnames(B) <- colnames(S) <- NULL
  print(colnames(cfg[[1L]]$APredictor))
  print(head(cfg[[1L]]$APredictor))
  print(head(model3$summary.linear.predictor))
  saveRDS(list(rows = val, mean = B, scale = S, col = colnames(cfg[[1L]]$APredictor)), to("heldout_by_node.rds"), compress = FALSE)
  # Also export a compact vector of conditional regression summaries.
  b <- do.call(rbind, lapply(cfg, function(z) tail(z$improved.mean, 18L)))
  colnames(b) <- rownames(model3$summary.fixed)
  write_csv(as.data.frame(b), "by_node")
}
