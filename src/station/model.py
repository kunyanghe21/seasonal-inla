"""Model 3 likelihood, hyperpriors and training-only mode search."""

import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.optimize as opt
from scipy.linalg import circulant

import spd3

folder = Path("validation")
geom = os.getenv("GEOM", "779")
inputs = folder if geom == "779" else folder / geom
monthly = os.getenv("MONTHLY", "0") == "1"
# R-INLA's Model.ini uses the default N(0, precision=.15) on
# 2 atanh(yearrho). Only the two grouped AR(1)'s have pccor1.
copymean, copyprec = 1.0, 10.0
copyvar = 1e-8
df = pd.read_csv(inputs / "data.csv")
basis = pd.read_csv(inputs / "basis.csv").to_numpy()
ev, U = basis[:, 0], basis[:, 1:].T
BB = pd.read_csv(inputs / "copy.csv").to_numpy()
covariates = [
    "Tmax",
    "Precipitation",
    "Surface_pressure",
    "Wind",
    "Burnt_area",
    "Extreme_drought",
    "GDP",
    "Pop",
]


def data(training):
    p = df[(df.year.lt(2021) == training) & df.pm.notna()]
    o = df[(df.year.lt(2021) == training) & df.oz.notna()]
    a = pd.concat([p, o])
    X = la.block_diag(
        *[np.column_stack([np.ones(len(r)), r[covariates].to_numpy()]) for r in (p, o)]
    )
    return len(p), a, np.r_[p.pm.values, o.oz.values], X


np1, obs, y, X = data(True)
np2, test, yt, Xt = data(False)
assert [np1, len(y) - np1, np2, len(yt) - np2] == [3634, 7357, 989, 1812]


def keys(a, n):
    return a.site.values - 1 + (a.month.values - 1) * 181 + (np.arange(len(a)) >= n) * 2172


keys0, j = np.unique(keys(obs, np1), return_inverse=True)
kt = keys(test, np2)
q = len(keys0)
nc = 26
isO = np.arange(len(j)) >= np1
year = np.eye(4)[obs.year.values - 2017]
n = (keys0 < 2172).sum()


def effective(k):
    # A separate process for ozone always retains the observation month.
    return np.where((k >= 2172) & (not monthly), k % 181, k % 2172)


m = keys0 // 181 % 12
me = effective(keys0) // 181
ds = np.abs(me[:, None] - me[None, :]).astype(np.int8)
dv = np.abs(m[n:, None] - m[None, n:]).astype(np.int8)
sites = (keys0 % 181).astype(np.int32)
ii = sites[:, None] * 181 + sites[None, :]
copyerr = (BB.ravel()[ii[n:, n:]] * copyvar) * (ds[n:, n:] == 0)
names = [
    "range1",
    "sd1",
    "rho1",
    "range2",
    "sd2",
    "rho2",
    "yearprec",
    "yearrho",
    "yearcopy",
    "fieldcopy",
    "precPM",
    "precO",
]


def loadings(p, k):
    return np.where(k >= 2172, p[9], 1.0)


trho = [2, 5, 7]
tpos = [0, 1, 3, 4, 6, 10, 11]


def encode(p):
    u = np.array(p, dtype=float)
    u[tpos] = np.log(u[tpos])
    u[trho] = np.arctanh(u[trho])
    return u


def decode(u):
    p = u.copy()
    p[tpos] = np.exp(p[tpos])
    p[trho] = np.tanh(p[trho])
    return p


def inla_theta(p):
    h = encode(p)
    h[trho] *= 2
    return h[[10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]


lam = opt.brentq(lambda x: (1 - np.exp(-x)) / (1 - np.exp(-np.sqrt(2) * x)) - 0.95, 0.00001, 15)


def penalty(p):
    """Minus log prior on the R-INLA internal scales, including constants."""
    r = p[[0, 3]]
    s = p[[1, 4]]
    rho = p[[2, 5]]
    t = p[[6, 10]]
    a = -10 * np.log(0.9)
    b = -2 * np.log(0.1)
    l = -np.log(0.01) / 5.0
    result = np.sum(a / r + np.log(r) + b * s - np.log(s) - np.log(a * b))
    result += np.sum(
        lam * np.sqrt(1 - rho)
        + 0.5 * np.log(1 - rho)
        - np.log(1 - rho**2)
        + np.log(4 * (1 - np.exp(-np.sqrt(2) * lam)) / lam)
    )
    result += 0.5 * (0.15 * (2 * np.arctanh(p[7])) ** 2 + np.log(2 * np.pi / 0.15))
    result += np.sum(0.00005 * t - np.log(t) - np.log(0.00005))
    result += np.log(2 / l) + 0.5 * np.log(p[11]) + l / np.sqrt(p[11])
    result += 0.5 * (10 * (p[8] - 1) ** 2 + np.log(2 * np.pi / 10))
    result += 0.5 * (copyprec * (p[9] - copymean) ** 2 + np.log(2 * np.pi / copyprec))
    return result


def temporal(r):
    h = np.arange(12)
    return (r**h + r ** (12 - h)) / (1 - r**12)


def prior_beta(p):
    T = p[7] ** la.toeplitz(np.arange(4)) / p[6]
    P = la.block_diag(0.001 * np.eye(18), la.inv(T), np.eye(4))
    V = la.block_diag(1000 * np.eye(18), T, np.eye(4))
    Z = np.column_stack(
        (X, year * np.where(isO, p[8], 1.0)[:, None], np.sqrt(copyvar) * year * isO[:, None])
    )
    return P, V, Z


def lik(p, eta):
    a = p[10]
    b = 1 / np.sqrt(p[11])
    r = y - eta
    z = np.exp(-r[np1:] / b)
    w = z / b**2
    loss = 0.5 * (np1 * np.log(2 * np.pi / a) + a * (r[:np1] @ r[:np1])) + np.sum(
        np.log(b) + r[np1:] / b + z
    )
    return loss, np.r_[a * r[:np1], (1 - z) / b], np.r_[np.full(np1, a), w], 0.0


def agg(x):
    if x.ndim == 1:
        return np.bincount(j, weights=x, minlength=q)
    return np.stack([agg(v) for v in x.T], axis=1)


def ld(c):
    return 2 * np.log(np.diag(c[0])).sum()


def mode(p, K, Z, P, init, factor, polish=False):
    if init is None:
        a = np.zeros(q)
        m = la.lstsq(Z[:, :18], y)[0]
        m = np.r_[m, np.zeros(8)]
    else:
        a, m = init
    x = K @ a

    def value(a, x, m):
        eta = x[j] + Z @ m
        l, g, w, d = lik(p, eta)
        return l + 0.5 * (a @ x + m @ P @ m), g, w, d, eta

    last = False
    for it in range(45):
        f, g, w, d, eta = value(a, x, m)
        out = factor(K, Z, P, w)
        r = agg(g) - a
        s = Z.T @ g - P @ m
        da, dx, dm = out[0](r, s)
        dec = r @ dx + s @ dm
        if abs(dec) < 1.0e-12 and (not polish or last or abs(dec) < 1.0e-20):
            return f, g, w, d, eta, a, m, out, it, dec
        last = abs(dec) < 1.0e-12
        if abs(dec) < 1.0e-7:
            a = a + da
            m = m + dm
            x = K @ a
            continue
        for t in 2.0 ** (-np.arange(30)):
            if value(a + t * da, x + t * dx, m + t * dm)[0] <= f - 0.01 * t * dec:
                a = a + t * da
                m = m + t * dm
                x = x + t * dx
                break
        else:
            raise ValueError(("backtracking", it, dec, f))
    raise ValueError(("mode did not converge", it, dec))


# Implicit derivatives of the Laplace objective


dZ = np.zeros((len(y), nc))
dZ[isO, 18:22] = year[isO]
lag_key = ii * 12 + ds
extra_key = ii[n:, n:] * 12 + dv


def collapse(A):
    return np.bincount(lag_key.ravel(), A.ravel(), minlength=len(U) ** 2 * 12).reshape(-1, 12)


def site_factors(p):
    k2 = 8 / p[0] ** 2
    d = U * (np.sqrt(4 * np.pi * k2) * p[1] / (k2 + ev))
    S = d @ d.T
    dS = (d * (2 * k2 / (k2 + ev) - 1)) @ d.T
    r = p[2]
    h = np.arange(12)
    T = temporal(r)
    dT = (
        (h * r ** np.maximum(h - 1, 0) + (12 - h) * r ** (11 - h) + 12 * r**11 * T)
        * (1 - r * r)
        / (1 - r**12)
    )
    return S, T, dS + dS.T, dT


def factor(K, Z, P, w):
    R = agg(w)
    if R.min() < 1e-12:
        # (I + R K)^(-1) = I - sqrt(R) (I+sqrt(R) K sqrt(R))^(-1) sqrt(R) K.
        # This factorization is used only during Newton iteration if a
        # preliminary predictor has an exceptionally small Gumbel curvature.
        t = np.sqrt(R)
        C = K * t[:, None]
        C *= t[None, :]
        C.flat[:: q + 1] += 1.0
        L = spd3.chol(C.T, overwrite=True)
        E = agg(w[:, None] * Z)
        A = E - t[:, None] * spd3.solve(L, t[:, None] * (K @ E))
        TE = K @ A
        S = spd3.chol(P + Z.T @ (w[:, None] * Z) - E.T @ TE)

        def step(r, s):
            dm = spd3.solve(S, s - TE.T @ r)
            da = r - t * spd3.solve(L, t * (K @ r)) - A @ dm
            return da, K @ da, dm

        return step, L, S, A, TE, None, R
    J = 1 / R
    E = agg(w[:, None] * Z)
    H = K.copy(order="F")
    H.flat[:: q + 1] += J
    L = spd3.chol(H, overwrite=True)
    A = spd3.solve(L, J[:, None] * E)
    TE = J[:, None] * (E - A)
    S = spd3.chol(P + Z.T @ (w[:, None] * Z) - E.T @ TE)

    def step(a, b):
        dm = spd3.solve(S, b - TE.T @ a)
        da = spd3.solve(L, J * a) - A @ dm
        dx = J * (a - E @ dm - da)
        return da, dx, dm

    return step, L, S, A, TE, J, R


def evaluate(u, init=None, gradient=True, details=False):
    p = decode(u)
    sw = site_factors(p[:3])
    sv = site_factors(p[3:6])
    K = sw[0].ravel()[ii] * sw[1][ds]
    load = loadings(p, keys0)
    K[n:] *= load[n:, None]
    K[:, n:] *= load[None, n:]
    K[n:, n:] += sv[0].ravel()[ii[n:, n:]] * sv[1][dv] + copyerr
    P, V, Z = prior_beta(p)
    f, g, w, d, eta, a, m, out, it, dec = mode(p, K, Z, P, init, factor, polish=True)
    step, L, S, A, TE, J, R = out
    if J is None:
        raise ValueError("small final curvature requires square-root determinant")
    total = f + 0.5 * (d + ld(L) + np.log(R).sum() + ld(S) + np.linalg.slogdet(V)[1]) + penalty(p)
    if not gradient:
        return total
    Si = spd3.solve(S, np.eye(nc))
    B = Z - TE[j]
    BSi = B @ Si
    H = spd3.invert(L)
    diagT = J - J * J * np.diag(H)
    var = diagT[j] + np.einsum("ij,ij->i", BSi, B)
    ell = 0.5 * np.sqrt(p[11]) * (w * var * isO)
    aa, ax, am = step(agg(ell), Z.T @ ell)
    at = ax[j] + Z @ am
    explicit = ell - w * at - g
    grad = np.zeros_like(u)
    h = 1.0e-5
    for k in range(len(u)):
        v = np.zeros_like(u)
        v[k] = h
        hi, lo = decode(u + v), decode(u - v)
        grad[k] = (penalty(hi) - penalty(lo)) / (2 * h)
        if k in (6, 7):
            dP = (prior_beta(hi)[0] - prior_beta(lo)[0]) / (2 * h)
            grad[k] += 0.5 * (np.sum((Si - V) * dP) + m @ dP @ m) - am @ dP @ m
        if k >= 10:
            hp = lik(hi, eta)
            lp = lik(lo, eta)
            grad[k] += (
                (hp[0] - lp[0])
                + at @ (hp[1] - lp[1])
                + 0.5 * ((hp[3] - lp[3]) + var @ (hp[2] - lp[2]))
            ) / (2 * h)
    grad[8] += explicit @ (dZ @ m) + g @ (dZ @ am) + w @ np.einsum("ij,ij->i", BSi, dZ)
    H -= (A @ Si) @ A.T
    H += np.outer(aa - a, a)
    H += np.outer(a, aa)
    H *= 0.5
    Vpart = np.bincount(extra_key.ravel(), H[n:, n:].ravel(), minlength=len(U) ** 2 * 12).reshape(
        -1, 12
    )
    # Unscaled derivative w.r.t. beta_5 includes both halves of the cross term.
    dW = sw[0].ravel()[ii[n:]] * sw[1][ds[n:]]
    dW *= H[n:]
    dl = 2 * (dW @ load)
    grad[9] += dl.sum()
    H[n:] *= load[n:, None]
    H[:, n:] *= load[None, n:]
    for l, G, (S0, T, dS, dT) in [(0, collapse(H), sw), (3, Vpart, sv)]:
        tmp = G @ T
        grad[l] += dS.ravel() @ tmp
        grad[l + 1] += 2 * (S0.ravel() @ tmp)
        grad[l + 2] += S0.ravel() @ (G @ dT)
    if not np.isfinite(grad).all() or not np.isfinite(total) or var.min() <= 0:
        raise ValueError("nonfinite objective, gradient or invalid variance")
    out = (total, grad, (a, m), Si, dec)
    if details:
        return (*out, eta, g, it)
    return out


# Initial values, conditional predictions and optimization


warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


def initial(label):
    p = np.array(
        [3.902, 0.792, 0.915, 2.061, 0.484, 0.979, 66.67, 0.70, -0.035, 0.348, 8.27, 124.266]
    )
    if label == "positive":
        p[:10] = [3.25, 0.8, 0.92, 3, 0.45, 0.975, 300.0, 0.1, 0.1, 1.25]
    elif label == "alt":
        p[:10] = [3, 0.8, 0.85, 3, 0.45, 0.98, 200.0, -0.25, -0.05, -0.03]
    elif label == "pre":
        p[:] = [
            2.917,
            0.618,
            0.907,
            2.851,
            0.461,
            0.976,
            43.959,
            0.561,
            0.005,
            -0.708,
            8.466,
            212.865,
        ]
    elif label == "negative":
        p[:10] = [3.5, 1.2, 0.965, 2, 0.30, 0.95, 265.0, -0.36, -0.045, -0.7]
    else:
        assert label == "journal"
    return p


def predict(p, a, m):
    # The fifth annual effect has prior conditional mean rho_y times the fourth.
    extra = kt >= 2172
    eta = Xt @ m[:18] + np.where(extra, p[8], 1.0) * (p[7] * m[21])
    for ell in (0, 1):
        S, T, *_ = site_factors(p[3 * ell : 3 * ell + 3])
        grid = np.zeros(12 * len(S))
        key = (lambda x: effective(x)) if ell == 0 else (lambda x: x % 2172)
        load = (keys0 >= 2172) if ell else loadings(p, keys0)
        np.add.at(grid, key(keys0), load * a)
        z = circulant(T) @ grid.reshape(12, len(S)) @ S.T
        eta += z.ravel()[key(kt)] * (extra if ell else loadings(p, kt))
    grid = np.zeros(2172)
    np.add.at(grid, effective(keys0[n:]), a[n:])
    eta += extra * (grid.reshape(12, 181) @ BB.T).ravel()[effective(kt)] * copyvar
    return eta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--label", default="journal")
    ap.add_argument("--hessian", action="store_true")
    args = ap.parse_args()
    dest = folder / "results" / args.tag
    dest.mkdir(exist_ok=True, parents=True)
    t0 = time.perf_counter()
    p0 = initial(args.label)
    scales = np.array(
        [
            0.13,
            0.13,
            0.15,
            0.13,
            0.13,
            0.15,
            0.7,
            0.6,
            0.05,
            0.15 if not monthly else 0.05,
            0.04,
            0.05,
        ]
    )
    u0 = encode(p0)
    lo = encode([0.1, 0.01, -0.995, 0.1, 0.01, -0.995, 0.2, -0.995, -3, -3, 0.5, 1])
    hi = encode([100, 5, 0.9999, 100, 5, 0.9999, 1.0e6, 0.9999, 3, 3, 100, 1.0e4])
    bounds = list(zip((lo - u0) / scales, (hi - u0) / scales))
    state = previous = None
    trace = []

    def objective(v):
        nonlocal state, previous
        u = u0 + scales * v
        if previous is not None and np.max(abs(u - previous)) > 0.38:
            state = None
        previous = u.copy()
        try:
            f, g, state, si, dec, eta, sc, it = evaluate(u, state, details=True)
        except (ValueError, np.linalg.LinAlgError):
            if state is None:
                raise
            print("Cold restart for the latent Newton iteration", flush=True)
            f, g, state, si, dec, eta, sc, it = evaluate(u, None, details=True)
        assert np.isfinite(f) and np.isfinite(g).all()
        gr = g * scales
        p = decode(u)
        trace.append([f, max(abs(gr)), dec, it, *p])
        if len(trace) % 3 == 0:
            pd.DataFrame(
                trace, columns=["objective", "gradient", "decrement", "iterations", *names]
            ).to_csv(dest / "trace.csv", index=False)
        print(
            "eval",
            args.tag,
            len(trace),
            round(f, 8),
            round(max(abs(gr)), 8),
            it,
            "year,field",
            np.round(p[8:10], 6),
            flush=True,
        )
        return f, gr

    v0 = np.zeros_like(u0)
    ans = opt.minimize(
        objective,
        v0,
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options=dict(ftol=1.0e-14, gtol=2e-5, maxiter=150, maxcor=14),
    )
    print("status", ans.message, flush=True)
    pd.DataFrame(
        trace, columns=["objective", "gradient", "decrement", "iterations", *names]
    ).to_csv(dest / "trace.csv", index=False)
    u = u0 + ans.x * scales
    p = decode(u)
    f, g, (a, m), Si, dec, eta, sc, it = evaluate(u, None, details=True)
    err = g * scales
    print("cold check", f, abs(f - ans.fun), max(abs(err)), flush=True)
    assert ans.success and abs(f - ans.fun) < 1e-5 and max(abs(err)) < 0.001
    pred = predict(p, a, m)
    scores = {}
    for name, sub in [("pm", slice(None, np2)), ("oz", slice(np2, None))]:
        scores[name + "_rmse"] = np.sqrt(np.mean((pred[sub] - yt[sub]) ** 2))
        scores[name + "_cor"] = np.corrcoef(pred[sub], yt[sub])[0, 1]
    row = dict(
        tag=args.tag,
        geom=geom,
        monthly=monthly,
        initial=args.label,
        copy_precision=1 / copyvar,
        prior_mean=copymean,
        prior_prec=copyprec,
        objective=f,
        loglik=penalty(p) - f,
        error=max(abs(err)),
        steps=len(trace),
        sec=time.perf_counter() - t0,
        **dict(zip(names, p)),
        **scores,
    )
    pd.DataFrame([row]).to_csv(dest / "fit.csv", index=False)
    np.savetxt(dest / "theta.txt", inla_theta(p))
    np.savez_compressed(
        dest / "details.npz", h=p, obs=eta, forecast=pred, coef=m, score=sc, mode=a
    )
    print(row, flush=True)
    if args.hessian:
        H = []
        for v in np.eye(len(u)) * 0.001:
            dif = (
                (evaluate(u + v * scales, (a, m))[1] - evaluate(u - v * scales, (a, m))[1])
                * scales
                / 0.002
            )
            H.append(dif)
        H = np.asarray(H)
        skew = abs(H - H.T).max()
        H = (H + H.T) * 0.5
        print("max Hessian skew", skew, "min eigenvalue", np.linalg.eigvalsh(H).min())
        assert np.linalg.eigvalsh(H).min() > 0 and skew < 0.001
        cov = np.linalg.inv(H) * np.outer(scales, scales)
        np.save(dest / "cov.npy", cov)
        print("annual, shared log-posterior curvature sds", np.sqrt(np.diag(cov)[8:10]))


if __name__ == "__main__":
    main()
