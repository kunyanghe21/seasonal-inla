# Run each stage in a fresh R process. This keeps the timers independent.
args <- commandArgs(TRUE)
task <- args[1]
if (task == "data") {
  # Derive both panels from the same set of site identifiers.
  args <- args[-1]
  stopifnot(length(args) == 1)
  d <- read.csv(args[1])
  stopifnot(
    nrow(d) == 10860, !anyDuplicated(d[c("latitude", "longitude", "year", "month")]),
    all(d$pm > 0, na.rm = TRUE), all(d$ozone > 0, na.rm = TRUE),
    all(d$year %in% 2017:2021), all(d$month %in% 1:12)
  )
  xy <- unique(d[c("longitude", "latitude")])
  stopifnot(nrow(xy) == 181)
  id <- function(x) paste(x$longitude, x$latitude)
  d$site <- match(id(d), id(xy))
  stopifnot(!anyNA(d$site))

  # Sufficient statistics for the Gaussian model, in site order within month.
  pm <- log(d$pm) - 2
  idx <- d$site + (d$month - 1) * nrow(xy)
  group <- factor(idx, levels = 1:(nrow(xy) * 12))
  total <- function(v, train = TRUE) as.numeric(tapply(ifelse((d$year < 2021) == train, v, 0), group, sum, na.rm = TRUE))
  a <- data.frame(
    site = rep(seq_len(nrow(xy)), 12), month = rep(1:12, each = nrow(xy)),
    n = total(!is.na(pm)), sy = total(pm), sy2 = total(pm^2),
    test = ifelse(total(!is.na(pm), FALSE) > 0, total(pm, FALSE), NA_real_)
  )
  stopifnot(sum(a$n) == 3634, sum(!is.na(a$test)) == 989)
  write.csv(xy, "data/sites.csv", row.names = FALSE)
  write.csv(a, "data/monthly.csv", row.names = FALSE)

  # Standardize covariates on the training years for the extra-error model.
  x <- d[c("temperature", "precipitation", "surface_pressure", "wind", "fire_burnt_area", "drought", "GDP", "population")]
  std <- function(y) {
    v <- y[d$year < 2021]
    (y - mean(v)) / sd(v)
  }
  x[-6] <- lapply(x[-6], std)
  x$drought <- as.numeric(x$drought > 2)
  z <- data.frame(d[c("site", "year", "month")], pm = log(d$pm), oz = log(d$ozone), x)
  stopifnot(!anyNA(x), all(z$pm > 0, na.rm = TRUE))
  write.csv(z, "data/model3.csv", row.names = FALSE)
  quit(save = "no")
}
source("code/model.R")

if (task == "grid") {
  d <- california()
  grid <- expand.grid(
    sigma = c(.30, .35, .40, .45, .50), rho = c(.10, .45, .75, .93),
    tau = c(.20, .35, .50, .65), kappa = c(5, 12, 24)
  )
  methods3 <- c("joint", "mesh", "station")
  # Warm up each implementation. Timed scans never share factors.
  for (h in methods3) invisible(fit(prepare(d, h), plan()))
  sweep_times <- list()
  out <- list()
  for (rr in 1:3) {
    for (h in methods3[(0:2 + rr - 1) %% 3 + 1]) {
      gc(FALSE)
      start <- tick()
      z <- prepare(d, h)
      cache <- new.env(parent = emptyenv())
      fits <- lapply(1:nrow(grid), function(i) fit(z, as.list(grid[i, ]), cache))
      elapsed <- tick() - start
      if (rr == 1 && h == "joint") refs <- fits
      for (i in seq_along(fits)) {
        f <- fits[[i]]
        dll <- abs(f$ll - refs[[i]]$ll)
        dx <- relerr(f$x, refs[[i]]$x)
        stopifnot(dll < 1e-6, dx < 1e-7)
        out[[length(out) + 1]] <- data.frame(
          rep = rr, method = h, id = i, grid[i, ], ms = f$ms, score = f$ll,
          abs_ll = dll, relative_mean = dx
        )
      }
      sweep_times[[length(sweep_times) + 1]] <- data.frame(rep = rr, method = h, ms = elapsed)
      write_table(do.call(rbind, sweep_times), "sweeps")
      write_table(do.call(rbind, out), "grid")
      cat("scan", rr, h, elapsed, "\n")
    }
  }
  scores <- vapply(refs, function(f) f$ll, 0.)
  id <- which.max(scores)
  p <- as.list(grid[id, ])
  print(grid[id, ])
  print(scores[id])
  best <- fit(prepare(d, "station"), p)
  check <- dense_fit(d, p, TRUE)
  stopifnot(abs(check$ll - best$ll) < 1e-6, relerr(check$x, best$x) < 1e-7)
  write_table(data.frame(
    id = id, grid[id, ], score = best$ll, dense = check$ll,
    relative_mean = relerr(check$x, best$x), abs_ll = abs(check$ll - best$ll)
  ), "selected")
  keep <- which(!is.na(d$test), arr.ind = TRUE)
  idx <- function(v) v[keep]
  ybar <- sum(d$Y) / sum(d$N)
  by_month <- colSums(d$Y) / colSums(d$N)
  local <- idx(d$Y) / idx(d$N)
  fallback <- by_month[keep[, 2]]
  local[!is.finite(local)] <- fallback[!is.finite(local)]
  pred <- data.frame(
    site = keep[, 1], month = keep[, 2], count = idx(d$N), actual = 2 + idx(d$test),
    global = 2 + ybar, month_mean = 2 + fallback, local = 2 + local,
    fitted_mean = 2 + idx(as.matrix(d$A %*% best$x)), sd = check$sd
  )
  write_table(pred, "predictions")
  summary_scores <- do.call(rbind, lapply(c("global", "month_mean", "local", "fitted_mean"), function(name) {
    e <- pred[[name]] - pred$actual
    data.frame(
      method = name, rmse = sqrt(mean(e^2)), mae = mean(abs(e)), bias = mean(e),
      rmse_seen = sqrt(mean(e[pred$count > 0]^2)), rmse_new = sqrt(mean(e[pred$count == 0]^2))
    )
  }))
  write_table(summary_scores, "prediction_metrics")
} else if (task == "fixed") {
  timed_inla()
} else if (task == "precision") {
  test_precision()
} else if (task == "intervals") {
  interval_run()
} else if (task == "reference") {
  # Dense calendar-order Gaussian conditioning. No R-INLA or Fourier solver.
  d <- california(23)
  L <- fac(spatial(d$g, 12, .50))
  V <- as.matrix(d$A %*% slv(L, as.matrix(t(d$A))))
  Ct <- solve(as.matrix(time_info(.75)$Q))
  obs <- which(d$N > 0, arr.ind = TRUE)
  hold <- which(!is.na(d$test), arr.ind = TRUE)
  i <- obs[, 1]; t <- obs[, 2]; j <- hold[, 1]; h <- hold[, 2]
  n <- d$N[obs]
  y <- d$Y[obs] / sqrt(n)
  S0 <- d$ss - sum(y * y)
  G <- Ct[t, t] * V[i, i] * tcrossprod(sqrt(n))
  E <- eigen(G, symmetric = TRUE)
  load <- sweep(Ct[h, t] * V[j, i], 2, sqrt(n), "*") %*% E$vectors
  scale <- diag(Ct)[h] * diag(V)[j]
  u <- as.numeric(crossprod(E$vectors, y))
  get_stats <- function(a) {
    lambda <- exp(a)
    prec <- 1 / outer(E$values, 1 / lambda, "+")
    logw <- .5 * (colSums(log(prec)) - as.numeric(crossprod(u^2, prec)) +
                (d$n - length(y)) * a - S0 * lambda) + dgamma(lambda, 2, rate = .32, log = TRUE) + a
    w <- exp(logw - max(logw))
    if (length(w) > 1) {
      stopifnot(max(w[c(1, length(w))]) < 1e-20)
      w[c(1, length(w))] <- w[c(1, length(w))] / 2
    }
    w <- w / sum(w)
    m <- 2 + load %*% (u * prec)
    v <- scale - (load * load) %*% prec
    stopifnot(min(v) > 0)
    avg <- as.numeric(m %*% w)
    dev <- sqrt(as.numeric((v + (m - avg)^2) %*% w))
    q <- t(vapply(seq_along(j), function(k) {
      a <- m[k, ];b <- sqrt(v[k, ])
      if (length(w) == 1L) return(a + b * qnorm(c(.025, .5, .975)))
      vapply(c(.025, .5, .975), function(p)
        uniroot(function(r) sum(w * pnorm((r - a) / b)) - p, c(min(a - 9 * b), max(a + 9 * b)), tol = 1e-12)$root, 0.)
    }, numeric(3)))
    data.frame(mean = avg, sd = dev, lo = q[, 1], median = q[, 2], hi = q[, 3])
  }
  fixed <- get_stats(log(1 / .4^2))
  grid1 <- get_stats(seq(1.1, 2.3, by = .005))
  grid2 <- get_stats(seq(1.1, 2.3, by = .0025))
  print(sapply(abs(grid1 - grid2), max))
  f <- read.csv("results/predictions.csv")
  stopifnot(all(f$site == j), all(f$month == h), max(abs(grid1 - grid2)) < 1e-8,
            max(abs(fixed$mean - f$fitted_mean)) < 1e-8, max(abs(sqrt(fixed$sd^2 + .16) - f$sd)) < 1e-8)
  r <- data.frame(mix = rep(c(FALSE, TRUE), each = length(j)), site = j, month = h, rbind(fixed, grid2))
  write_table(r, "interval_reference")
} else if (task == "contrasts") {
  # Observation-space calculation independent of the Fourier solver and R-INLA.
  # Compare the full posterior for noise precision and those formed by naively
  # treating the two compressed data sets as the entire Gaussian likelihood.
  run_contrasts <- function(side) {
    d <- california(side)
    q <- fac(spatial(d$g, 12, .50))
    V <- as.matrix(d$A %*% slv(q, as.matrix(t(d$A))))
    Ct <- solve(as.matrix(time_info(.75)$Q))
    ind <- which(d$N > 0, arr.ind = TRUE)
    i <- ind[, 1]
    t <- ind[, 2]
    n <- d$N[ind]
    y <- d$Y[ind] / sqrt(n)
    S0 <- d$ss - sum(y^2)
    G <- Ct[t, t] * V[i, i] * tcrossprod(sqrt(n))
    ev <- eigen(G, symmetric = TRUE)
    stopifnot(min(ev$values) > -1e-10)
    w <- as.numeric(crossprod(ev$vectors, y))^2
    b <- apply(d$N, 1, min)
    counts <- c(full = d$n, calendar = length(n), split = sum(b > 0) * 12 + sum(d$N > b))
    # Grid in log precision. Each column is one occupied station-month pair.
    a <- seq(log(.5), log(.5) + 5, by = .0025)
    lambda <- exp(a)
    z <- outer(1 / lambda, ev$values, "+")
    base <- -.5 * (rowSums(log(z)) + as.numeric((1 / z) %*% w)) + dgamma(lambda, shape = 2, rate = .32, log = TRUE)
    do.call(rbind, lapply(names(counts), function(h) {
      logd <- base + (counts[h] - length(n)) * a / 2
      if (h == "full") logd <- logd - S0 * lambda / 2
      m <- exp(logd + a - max(logd + a))
      stopifnot(max(m[c(1, length(m))]) < 1e-20)
      m[c(1, length(m))] <- m[c(1, length(m))] / 2
      m <- m / sum(m)
      mu <- sum(lambda * m)
      sd <- sqrt(sum((lambda - mu)^2 * m))
      coarse <- seq(1, length(m), by = 2)
      stopifnot(abs(sum(lambda[coarse] * m[coarse]) / sum(m[coarse]) - mu) < 1e-7)
      cat(side, h, counts[h], S0, mu, sd, "\n")
      if (h == "full") {
        u <- read.csv("results/inla_precision.csv")
        stopifnot(
          max(abs(u$ref_mean[u$side == side] - mu)) < 1e-7,
          max(abs(u$ref_sd[u$side == side] - sd)) < 1e-7
        )
      }
      data.frame(
        side = side, model = h, precision = lambda, density = m / (lambda * .0025),
        post_mean = mu, post_sd = sd
      )
    }))
  }
  write_table(do.call(rbind, lapply(c(23, 34), run_contrasts)), "contrasts")
} else if (task == "networks") {
  # Compare both representations on the same panels, including the time to select a basis.
  select_basis <- function(d) if (d$g$n < 529) "calendar" else "split"
  trial <- function(side, case, seed) {
    g <- geometry(side); set.seed(seed + 100 * case)
    s <- c(60, 120, 180, 120)[case]
    xy <- matrix(runif(2 * s, .02, .98), s)
    A <- project(xy, g)
    N <- Y <- SS <- matrix(0, s, 12)
    start <- sample(0:11, s, TRUE)
    signal <- outer(sin(2 * pi * xy[, 2]), sin(2 * pi * (1:12) / 12)) +
              outer(cos(4 * pi * xy[, 1]), cos(4 * pi * (1:12) / 12))
    for (i in seq_len(c(1, 3, 1, 1)[case])) {
      use <- switch(case, 1, matrix(rbinom(s * 12, 1, .85), s), matrix(rbinom(s * 12, 1, .65), s),
                    outer(start, 0:11, function(t, m) (m - t) %% 12 >= 6))
      y <- signal + matrix(rnorm(12 * s, sd = .35), s)
      N <- N + use; Y <- Y + use * y; SS <- SS + use * y * y
    }
    panel(g, A, N, Y, SS)
  }

  choose <- function(d) {
    fraction <- 12 * sum(apply(d$N, 1, min)) / sum(d$N)
    if (d$g$n >= 529 && fraction >= .4) "split" else "calendar"
  }

  validation_panel <- function(side, case, seed) {
    g <- geometry(side); set.seed(seed + 100 * case)
    s <- c(95, 160, 160)[case]
    xy <- matrix(runif(2 * s, .02, .98), s)
    A <- project(xy, g)
    N <- Y <- SS <- matrix(0, s, 12)
    start <- sample(0:11, s, TRUE)
    signal <- outer(sin(2 * pi * xy[, 1]), cos(2 * pi * (0:11) / 12))
    for (i in seq_len(c(1, 4, 1)[case])) {
      use <- switch(case, 1, if (i == 1) outer(start, 0:11, function(t, m) (m - t) %% 12 >= 3) else 1,
                    matrix(rbinom(s * 12, 1, .75), s))
      y <- signal + matrix(rnorm(12 * s, sd = .4), s)
      N <- N + use; Y <- Y + use * y; SS <- SS + use * y * y
    }
    panel(g, A, N, Y, SS)
  }

  study <- match.arg(args[2], c("holdout", "route", "route_repeat"))
  holdout <- study == "holdout"
  if (holdout) {
    set.seed(67131)
    cfg <- expand.grid(side = c(13, 30), case = 1:4, seed = 8101:8103)
    first <- c("split", "calendar")
    build <- trial
    select <- select_basis
    warmup <- 8010
  } else {
    set.seed(302)
    cfg <- expand.grid(side = c(15, 31), case = 1:3, seed = 9101:9103)
    first <- c("calendar", "split")
    build <- validation_panel
    select <- choose
    warmup <- 8020
  }
  cfg <- cfg[sample(nrow(cfg)), ]
  for (method in first) invisible(gonative(problem(trial(13, 2, warmup), plan(), method)))
  if (study == "route_repeat") first <- rev(first)

  rows <- list()
  for (i in seq_len(nrow(cfg))) {
    a <- cfg[i, ]
    d <- build(a$side, a$case, a$seed)
    p <- if (holdout) plan(rho = c(.3, .7, .9, -.4)[a$case]) else
      plan(10, .65, c(.5, .85, .65)[a$case], .4)
    target <- fit(prepare(d, "joint"), p)
    methods <- if (i %% 2) first else rev(first)
    for (method in methods) {
      gc(FALSE)
      t0 <- tick()
      chosen <- select(d)
      if (!holdout) decision_ms <- tick() - t0
      z <- problem(d, p, method)
      ans <- gonative(z)
      total <- tick() - t0
      row <- data.frame(a, stations = d$s, n = d$n, method, chosen,
                        first = method == methods[1], elapsed_ms = total,
                        rel = relerr(ans$x, target$x), dll = abs(ans$ll - target$ll))
      if (!holdout) {
        row$fraction <- 12 * sum(apply(d$N, 1, min)) / sum(d$N)
        row$decision_ms <- decision_ms
      }
      stopifnot(row$rel < 1e-7, row$dll < 1e-4)
      rows[[length(rows) + 1]] <- row
      write_table(do.call(rbind, rows), study)
    }
  }
} else if (task == "joint") {

    lib <- compile_prior()
    d <- california(23)
    routes <- c("split", "calendar", "calendar", "split", "split", "calendar")
    rows <- list()
    means <- data.frame(index = seq_len(12 * d$g$n))
    for (i in seq_along(routes)) {
      gc(FALSE)
      ans <- native4(d, routes[i], lib, verbose = d$g$side <= 10)
      print(ans$tab)
      rows[[i]] <- data.frame(side = d$g$side, run = i, ans$tab)
      means[[paste0(routes[i], i)]] <- ans$x
      write_table(do.call(rbind, rows), "four_native")
      write_table(means, "four_fields")
    }
} else if (task == "halton") {
  # Randomly shifted Halton integration of the four-dimensional hyperposterior.
  d <- california(23)
  S <- prepare(d, "station")
  C <- prepare(d, "joint")
  transform4 <- function(u) plan(exp(u[1]), exp(u[2]), tanh(u[3]), exp(-u[4] / 2))
  target <- function(u, detail = FALSE) {
    f <- fit(S, transform4(u))
    post <- f$ll + sum(dnorm(u[1:3], c(log(8), log(.6), 0), c(.8, .7, 1), log = TRUE)) +
      dgamma(exp(u[4]), 2, rate = .32, log = TRUE) + u[4]
    if (detail) list(x = as.numeric(f$x), ll = f$ll, post = post) else -post
  }
  mode4 <- optim(c(log(12), log(.7), atanh(.88), log(5.7)), target,
    method = "BFGS",
    lower = -Inf, upper = Inf, control = list(parscale = c(.13, .13, .08, .025), reltol = 1e-11), hessian = TRUE
  )
  stopifnot(mode4$convergence == 0)
  print(mode4$par)
  U <- chol(solve(mode4$hessian))
  radical <- function(base, n) {
    j <- seq_len(n)
    v <- numeric(n)
    f <- 1
    while (any(j > 0)) {
      f <- f / base
      v <- v + f * (j %% base)
      j <- j %/% base
    }
    v
  }
  n <- 512
  nu <- 7
  grid <- sapply(c(2, 3, 5, 7, 11), radical, n = n)
  nodes <- refs <- fields <- list()
  for (b in 1:6) {
    set.seed(671400 + b)
    q <- sweep(grid, 2, runif(5), "+") %% 1
    z <- qnorm(q[, 1:4]) / sqrt(qchisq(q[, 5], nu) / nu)
    u <- sweep(z %*% U, 2, mode4$par, "+")
    vals <- lapply(seq_len(n), function(i) target(u[i, ], TRUE))
    logw <- sapply(vals, function(v) v$post) + (nu + 4) / 2 * log1p(rowSums(z^2) / nu)
    w <- exp(logw - max(logw))
    w <- w / sum(w)
    for (j in c(1, which.max(w))) {
      ref <- fit(C, transform4(u[j, ]))
      refs[[length(refs) + 1]] <- data.frame(
        batch = b, draw = j, dll = abs(vals[[j]]$ll - ref$ll),
        rel = relerr(vals[[j]]$x, as.numeric(ref$x))
      )
    }
    nodes[[b]] <- data.frame(
      batch = b, draw = seq_len(n), range = sqrt(8) * exp(-u[, 1]),
      amplitude = exp(u[, 2]), rho = tanh(u[, 3]), precision = exp(u[, 4]), w = w, logw = logw
    )
    fields[[b]] <- as.numeric(sapply(vals, function(v) v$x) %*% w)
    print(c(b, 1 / sum(w^2), as.numeric(crossprod(w, as.matrix(nodes[[b]][3:6])))))
    write_table(do.call(rbind, nodes), "four_nodes")
    write_table(do.call(rbind, refs), "four_checks")
    write_table(data.frame(index = seq_along(fields[[1]]), do.call(cbind, fields)), "four_reference")
  }
} else if (task == "accuracy") {
  d <- california(23)
  f <- as.matrix(read.csv('results/four_fields.csv')[, -1])
  ref <- as.matrix(read.csv('results/four_reference.csv')[, -1])
  test <- function(x) as.matrix(d$A %*% matrix(x, ncol = 12))[!is.na(d$test)]
  q <- rowMeans(ref)
  score <- function(x) c(field_rel = relerr(x, q), prediction_rms = sqrt(mean((test(x) - test(q))^2)),
    maxpred = max(abs(test(x) - test(q))), log_rmse = sqrt(mean((test(x) - d$test[!is.na(d$test)])^2)))
  e <- data.frame(method = c(colnames(f), "reference"), t(apply(cbind(f, q), 2, score)))
  print(e)
  write_table(e, "four_accuracy")
} else stop("Unknown task")
