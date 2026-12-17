"""Compare dense and cyclic computations for the extra-error model."""

import time

start = time.perf_counter()

import sys
import warnings
from pathlib import Path

import likelihood as base
import numpy as np
import pandas as pd
from likelihood import (
    U,
    Xt,
    agg,
    components,
    decode,
    df,
    encode,
    ev,
    expand,
    inds,
    isO,
    j,
    keys0,
    kt,
    ld,
    lik,
    names,
    nc,
    np2,
    obs,
    penalty,
    prior,
    prior_beta,
    q,
    temporal,
    test,
    y,
    year,
    yt,
)
from scipy import linalg as la
from scipy import optimize as opt
from scipy.linalg import circulant

import spd3
from spd3 import lib

site = keys0 % 181
n = inds[2]
dZ = np.zeros((len(y), nc))
dZ[isO, -4:] = year[isO]
# The reduction to space and lag collects entries of the derivative of f(K).
lag_key = inds[1] * 12 + inds[0]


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


def dense_objective(u, init=None, gradient=True, details=False):
    p = decode(u)
    sw = site_factors(p[:3])
    sv = site_factors(p[3:6])
    K = expand(sw)
    K[n:] *= p[9]
    K[:, n:] *= p[9]
    K[n:, n:] += sv[0].ravel()[inds[1][n:, n:]] * sv[1][inds[0][n:, n:]]
    P, V, Z = prior_beta(p)
    f, g, w, d, eta, a, m, out, it, dec = base.mode(p, K, Z, P, init, factor, polish=True)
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
    r = w / p[12]
    r[~isO] = 0.0
    ell = 0.5 * np.sqrt(p[11]) * (1 - r) * (w * var * (1 - r) * isO + r)
    aa, ax, am = step(agg(ell), Z.T @ ell)
    at = ax[j] + Z @ am
    explicit = ell - w * at - g
    grad = np.zeros(13)
    h = 1.0e-5
    for k in range(13):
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
    Vpart = np.bincount(
        lag_key[n:, n:].ravel(), H[n:, n:].ravel(), minlength=len(U) ** 2 * 12
    ).reshape(-1, 12)
    # Unscaled derivative w.r.t. beta_5 includes both halves of the cross term.
    dW = sw[0].ravel()[inds[1][n:, :n]] * sw[1][inds[0][n:, :n]]
    grad[9] += 2 * (np.sum(H[n:, :n] * dW) + p[9] * sw[0].ravel() @ (Vpart @ sw[1]))
    H[n:] *= p[9]
    H[:, n:] *= p[9]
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


# Eliminate the monthly blocks in sequence


class SiteBasis:
    """Exact row space on the sites observed at least once for this field."""

    def __init__(self, sites):
        self.sites = np.unique(sites)
        a = U[self.sites, :]
        u, d, v = np.linalg.svd(a, full_matrices=False)
        self.n = int(np.count_nonzero(d > np.finfo(float).eps * max(a.shape) * d[0]))
        self.basis = np.ascontiguousarray(v[: self.n])
        self.left = np.zeros((len(U), self.n))
        self.left[self.sites] = u[:, : self.n] * d[: self.n]
        # Check the factorization by direct contraction, independently of BLAS.
        restored = np.einsum("ij,jk->ik", self.left[self.sites], self.basis, optimize=False)
        self.err = np.linalg.norm(a - restored) / np.linalg.norm(a)
        if not np.isfinite(self.err) or self.err > 5e-14:
            raise ValueError("loss of rank in site projection")

    def make(self, p, derivative):
        k2 = 8 / p[0] ** 2
        d = self.basis * (np.sqrt(4 * np.pi * k2) * p[1] / (k2 + ev))
        L = np.linalg.cholesky(d @ d.T)
        A = self.left @ L
        if not derivative:
            return A, None
        # d/d log range and d/d log amplitude.  L' = L Phi(L^-1 S' L^-T).
        dc = (d * (2 * k2 / (k2 + ev) - 1)) @ d.T
        inv = np.linalg.inv(L)
        B = inv @ (dc + dc.T) @ inv.T
        phi = np.tril(B)
        phi.flat[:: self.n + 1] *= 0.5
        return A, A @ phi


o = keys0 >= 2172
wsite = SiteBasis(keys0 % 181)
vsite = SiteBasis(keys0[o] % 181)
split = wsite.n
b = split + vsite.n
groups = [np.where((keys0 // 181) % 12 == i)[0] for i in range(12)]
off = 2 * np.pi * np.arange(12) / 12
cos = np.cos(off)


def inner(a, b):
    return np.einsum("...i,...i->...", a, b)


def dot(a, b):
    return float(np.einsum("ij,ij->", a, b))


class Cycle:
    def __init__(self, p, derivative=True):
        x, dx = wsite.make(p[:2], derivative)
        z, dz = vsite.make(p[3:5], derivative)
        mult = np.where(o, p[9], 1.0)[:, None]
        W = x[site] * mult
        V = z[site] * o[:, None]
        self.D = np.column_stack((W, V))
        self.blocks = [self.D[t, :] for t in groups]
        if derivative:
            self.derivs = [
                (0, slice(0, split), dx[site] * mult),
                (1, slice(0, split), W),
                (3, slice(split, None), dz[site] * o[:, None]),
                (4, slice(split, None), V),
                (9, slice(0, split), x[site] * o[:, None]),
            ]
        self.ar = p[[2, 5]]
        self.a = (1 + self.ar**2) / (1 - self.ar**2)
        self.c = -self.ar / (1 - self.ar**2)
        self.eig = self.a[:, None] + 2 * self.c[:, None] * cos
        self.n = np.array([split, vsite.n])
        self.logprior = self.n @ np.log(self.eig).sum(axis=1)
        self.diag = np.repeat(self.a, self.n)
        self.edge = np.repeat(self.c, self.n)

    def times(self, x):
        shape = (q,) + x.shape[2:]
        out = np.empty(shape)
        for t, D, v in zip(groups, self.blocks, x):
            out[t] = D @ v
        return out

    def transpose(self, r):
        return np.stack([D.T @ r[t] for D, t in zip(self.blocks, groups)])

    def prior(self, x):
        return x * self.diag + (np.roll(x, 1, 0) + np.roll(x, -1, 0)) * self.edge

    def covariance(self, r):
        # This applies the inverse cyclic precision to several columns at once.
        out = np.empty_like(r)
        for a, sl in zip(self.ar, [slice(0, split), slice(split, None)]):
            out[:, sl] = la.circulant(temporal(a)) @ r[:, sl]
        return out


class Eliminator:
    """Block LDL on months 0,...,10 leaving month 11 as a separator."""

    def __init__(self, cy, R):
        M = [D.T @ (R[t, None] * D) for D, t in zip(cy.blocks, groups)]
        for A in M:
            A.flat[:: b + 1] += cy.diag
        border = np.diag(cy.edge)
        self.G = []
        self.next = []
        self.last = []
        self.ld = 0.0
        for i in range(12):
            L = spd3.chol(M[i].T, overwrite=True)
            self.ld += 2 * np.log(np.diag(L[0])).sum()
            G = spd3.invert(L, True)
            self.G.append(G)
            if i == 11:
                break
            W = G @ border
            self.last.append(W)
            M[-1] -= border.T @ W
            if i == 10:
                continue
            B = G * cy.edge
            self.next.append(B)
            M[i + 1] -= cy.edge[:, None] * B
            border = -cy.edge[:, None] * W
            if i == 9:
                border.flat[:: b + 1] += cy.edge

    def solve(self, r):
        z = r.copy()
        for i in range(11):
            z[11] -= self.last[i].T @ z[i]
            if i < 10:
                z[i + 1] -= self.next[i].T @ z[i]
            z[i] = self.G[i] @ z[i]
        z[11] = self.G[11] @ z[11]
        for i in range(10, -1, -1):
            z[i] -= self.last[i] @ z[11]
            if i < 10:
                z[i] -= self.next[i] @ z[i + 1]
        return z

    def selected(self):
        # Return diagonal blocks and the sum of diagonals of adjacent blocks.
        last = self.G[-1]
        T = [None] * 11 + [last]
        prev = None
        edge = np.zeros(b)
        for i in range(10, -1, -1):
            W = self.last[i]
            cross = -W @ last
            if prev is None:
                edge += cross.diagonal()
                T[i] = self.G[i] - cross @ W.T
            else:
                B = self.next[i]
                near = -B @ T[i + 1] - W @ prev.T
                cross -= B @ prev
                T[i] = self.G[i] - cross @ W.T - near @ B.T
                edge += near.diagonal()
                if i == 0:
                    edge += cross.diagonal()
            prev = cross
        return T, edge


class Hessian:
    def __init__(self, cy, P, Z, w):
        self.R = agg(w)
        self.T = Eliminator(cy, self.R)
        wZ = w[:, None] * Z
        E = cy.transpose(agg(wZ))
        self.TE = self.T.solve(E)
        self.S = spd3.chol(P + Z.T @ wZ - E.reshape(-1, nc).T @ self.TE.reshape(-1, nc))

    def step(self, r, s):
        dm = spd3.solve(self.S, s - self.TE.reshape(-1, nc).T @ r.ravel())
        return self.T.solve(r) - self.TE @ dm, dm


def mode(p, cy, P, Z, init, pm_extra=1276.212):
    if init is None:
        x = np.zeros((12, b))
        m = np.r_[la.lstsq(Z[:, :18], y)[0], np.zeros(4)]
    else:
        a, m = init
        x = cy.covariance(cy.transpose(a))

    def value(x, m):
        eta = cy.times(x)[j] + Z @ m
        l, g, w, d = lik(p, eta, pm_extra)
        Qx = cy.prior(x)
        return l + 0.5 * (dot(x, Qx) + m @ P @ m), g, w, d, eta, Qx

    last = False
    for it in range(45):
        f, g, w, d, eta, Qx = value(x, m)
        H = Hessian(cy, P, Z, w)
        r = cy.transpose(agg(g)) - Qx
        s = Z.T @ g - P @ m
        dx, dm = H.step(r, s)
        dec = dot(r, dx) + s @ dm
        if abs(dec) < 1e-15 and (last or abs(dec) < 1.0e-20):
            return f, g, w, d, eta, x, m, H, it, dec
        last = abs(dec) < 1.0e-15
        if abs(dec) < 1e-7:
            x = x + dx
            m = m + dm
            continue
        for t in 2.0 ** (-np.arange(30)):
            if value(x + t * dx, m + t * dm)[0] <= f - 0.01 * t * dec:
                x = x + t * dx
                m = m + t * dm
                break
        else:
            raise ValueError(("backtracking", it, dec, f))
    raise ValueError(("mode did not converge", it, dec))


def cycle_objective(u, init=None, gradient=True, details=False):
    p = decode(u)
    cy = Cycle(p, gradient)
    P, V, Z = prior_beta(p)
    f, g, w, d, eta, x, m, H, it, dec = mode(p, cy, P, Z, init)
    total = (
        f + 0.5 * (d + H.T.ld - cy.logprior + base.ld(H.S) + np.linalg.slogdet(V)[1]) + penalty(p)
    )
    if not gradient:
        return total
    Si = spd3.solve(H.S, np.eye(nc))
    B = Z - cy.times(H.TE)[j]
    BSi = B @ Si
    T, edge = H.T.selected()
    DT = np.empty((q, b))
    for i, t in enumerate(groups):
        DT[t] = cy.blocks[i] @ T[i]
    var = inner(DT, cy.D)[j] + inner(BSi, B)
    # Implicit derivative of profiled weights w and error determinants.
    # For v=WrightOmega(...), v'=v/(1+v)/scale and w=t*v/(1+v).
    r = w / p[12]
    r[~isO] = 0.0
    ell = 0.5 * np.sqrt(p[11]) * (1 - r) * (w * var * (1 - r) * isO + r)
    ax, am = H.step(cy.transpose(agg(ell)), Z.T @ ell)
    at = cy.times(ax)[j] + Z @ am
    explicit = ell - w * at - g
    grad = np.zeros(13)
    h = 1.0e-5
    for k in range(13):
        v = np.zeros_like(u)
        v[k] = h
        hi, lo = decode(u + v), decode(u - v)
        grad[k] = (penalty(hi) - penalty(lo)) / (2 * h)
        if k in (6, 7):
            dP = (prior_beta(hi)[0] - prior_beta(lo)[0]) / (2 * h)
            grad[k] += 0.5 * (dot(Si - V, dP) + m @ dP @ m) - am @ dP @ m
        if k >= 10:
            hp = lik(hi, eta)
            lp = lik(lo, eta)
            grad[k] += (
                (hp[0] - lp[0])
                + at @ (hp[1] - lp[1])
                + 0.5 * ((hp[3] - lp[3]) + var @ (hp[2] - lp[2]))
            ) / (2 * h)
    grad[8] += explicit @ (dZ @ m) + g @ (dZ @ am) + w @ inner(BSi, dZ)
    # Derivative wrt spatial factors and the shared field loading.
    C = DT * H.R[:, None]
    A = agg(w[:, None] * BSi)
    e0 = agg(explicit)
    s0 = agg(g)
    for i, t in enumerate(groups):
        C[t] += e0[t, None] * x[i] + s0[t, None] * ax[i] - A[t] @ H.TE[i].T
    for k, sl, D in cy.derivs:
        grad[k] += dot(C[:, sl], D)
    # Traces against dQ need only diagonal and adjacent inverse blocks.
    G = H.TE @ Si
    diag = sum(a.diagonal() for a in T) + inner(G, H.TE).sum(0)
    edge += inner(G, np.roll(H.TE, -1, axis=0)).sum(0)
    for l, sl in enumerate((slice(0, split), slice(split, None))):
        # Derivatives wrt atanh(rho).
        da = -4 * cy.c[l]
        dc = -cy.a[l]
        dx = da * x[:, sl] + dc * (np.roll(x[:, sl], 1, 0) + np.roll(x[:, sl], -1, 0))
        prior = cy.n[l] * np.sum((da + 2 * dc * cos) / cy.eig[l])
        grad[2 + 3 * l] += 0.5 * (da * diag[sl].sum() + 2 * dc * edge[sl].sum() - prior) + dot(
            0.5 * x[:, sl] - ax[:, sl], dx
        )
    if not np.isfinite(grad).all() or not np.isfinite(total) or var.min() <= 0:
        raise ValueError("nonfinite objective, gradient or invalid variance")
    out = (total, grad, (agg(g), m), Si, dec)
    if details:
        return (*out, eta, g, it)
    return out


# Common initial Newton steps


def initialize():
    p = prior.copy()
    P, V, Z = prior_beta(p)
    cy = Cycle(p, False)
    m = np.r_[la.lstsq(Z[:, :18], y)[0], np.zeros(4)]
    x = np.zeros_like(cy.transpose(agg(y)))
    for i in range(12):
        eta = cy.times(x)[j] + Z @ m
        f, g, w, d = lik(p, eta)
        H = Hessian(cy, P, Z, w)
        dx, dm = H.step(cy.transpose(agg(g)) - cy.prior(x), Z.T @ g - P @ m)
        change = cy.times(dx)[j] + Z @ dm
        score = g - w * change
        x += dx
        m += dm
        if np.max(np.abs(change)) < 0.01:
            break
    print("initial steps", i + 1, "max change", np.max(np.abs(change)), flush=True)
    assert np.isfinite(score).all() and np.max(np.abs(change)) < 0.01
    pd.DataFrame(dict(row=obs.index + 1, pm=~isO, eta=eta + change, score=score)).to_csv(
        "results/joint_train.csv", index=False
    )
    pd.DataFrame(dict(name=names, estimate=p)).to_csv(
        "results/joint_refit_hyper.csv", index=False
    )


# Empirical Bayes estimation


warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


scale = np.array([0.13, 0.13, 0.15, 0.13, 0.13, 0.15, 0.7, 0.6, 0.05, 0.06, 0.04, 0.05, 0.12])
lo = np.array([0.1, 0.01, -0.995, 0.1, 0.01, -0.995, 0.2, -0.995, -2, -3, 0.5, 1, 1])
hi = np.array([30, 3, 0.999, 30, 3, 0.999, 1.0e5, 0.999, 2, 3, 100, 1.0e4, 2.0e5])


def initial(label):
    p0 = prior.copy()
    if label == "B":
        p0[[2, 5, 7, 8, 9]] = [0.8, 0.9, 0.0, 0.0, 0.3]
    else:
        assert label == "A"
    return p0


def predict(p, a, m):
    # K_test,train a, without constructing the rectangular covariance.
    extra = kt >= 2172
    eta = Xt @ m[:18] + np.where(extra, p[8], 1.0) * (p[7] * m[-1])
    for l, (S, T) in enumerate(components(p)):
        grid = np.zeros(12 * len(S))
        idx = keys0 % (12 * len(S))
        load = (keys0 >= 2172) if l else np.where(keys0 >= 2172, p[9], 1.0)
        np.add.at(grid, idx, load * a)
        z = circulant(T) @ grid.reshape(12, len(S)) @ S.T
        eta += z.ravel()[kt % (12 * len(S))] * (extra if l else np.where(extra, p[9], 1.0))
    return eta


def fit(method, label):
    if method == "cycle":
        evaluate = cycle_objective
    elif method == "dense":
        evaluate = dense_objective
    else:
        raise ValueError(method)
    p0 = initial(label)
    u0 = encode(p0)
    bounds = list(zip((encode(lo) - u0) / scale, (encode(hi) - u0) / scale))
    trace = []
    state = None
    previous = None

    def objective(v):
        nonlocal state, previous
        u = u0 + scale * v
        # Sharing a score over large hyperparameter steps can force all
        # curvatures at a site below machine precision. Both paths restart
        # from least squares at the same deterministic step threshold.
        if previous is not None and np.max(np.abs(u - previous)) > 0.35:
            state = None
        previous = u.copy()
        f, g, state, Si, dec, eta, sc, it = evaluate(u, state, details=True)
        assert np.isfinite(f) and np.isfinite(g).all() and np.isfinite(Si).all()
        trace.append([f, max(abs(g * scale)), dec, it, *decode(u)])
        print("eval", method, label, len(trace), f, max(abs(g * scale)), it, flush=True)
        return f, g * scale

    prep = time.perf_counter()
    ans = opt.minimize(
        objective,
        np.zeros(13),
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options=dict(ftol=1.0e-13, gtol=0.00005, maxiter=160, maxcor=16),
    )
    stop = time.perf_counter()
    print("optimizer", ans.message, ans.fun, max(abs(ans.jac)), flush=True)
    if not ans.success or max(abs(ans.jac)) > 0.0005:
        raise ValueError("incomplete optimization")
    u = u0 + ans.x * scale
    p = decode(u)
    # Re-solve independently at the optimum, including an initially cold Newton run.
    f, g, (a, m), Si, dec, eta, sc, it = evaluate(u, None, details=True)
    assert abs(f - ans.fun) < 1e-5 and np.isfinite(Si).all()
    pd.DataFrame(
        trace, columns=["objective", "gradient", "decrement", "iterations", *names]
    ).to_csv("results/joint_trace.csv", index=False)
    pd.DataFrame(dict(row=obs.index + 1, pm=~isO, eta=eta, score=sc)).to_csv(
        "results/joint_train.csv", index=False
    )
    # Same score-based prediction identity in both fits.
    loc = predict(p, agg(sc), m)
    pm = np.arange(len(kt)) < np2
    offset = np.where(pm, 2.0, 3.9)
    mean = loc + (~pm) * np.euler_gamma / np.sqrt(p[11])
    scores = []
    for group in (True, False):
        sel = pm == group
        for typ, val in [("location", loc), ("mean", mean)]:
            err = val[sel] - yt[sel]
            scores.append(
                [
                    785,
                    group,
                    typ,
                    sel.sum(),
                    np.sqrt(np.mean(err * err)),
                    np.corrcoef(val[sel], yt[sel])[0, 1],
                    err.mean(),
                ]
            )
    scores = pd.DataFrame(
        scores, columns=["mesh", "pm", "estimator", "n", "rmse", "cor", "error"]
    )
    scores.to_csv("results/joint_refit_scores.csv", index=False)
    print(scores)
    pd.DataFrame(
        dict(
            row=test.index.values + 1,
            pm=pm,
            value=yt + offset,
            location=loc + offset,
            mean=mean + offset,
        )
    ).to_csv("results/joint_refit_pred.csv", index=False)
    sd = np.sqrt(np.diag(Si))
    covariates = ["intercept"] + df.columns[5:].tolist()
    labels = [f"{r}_{k}" for r in ("P", "O") for k in covariates] + list(
        map(str, range(2017, 2021))
    )
    pd.DataFrame(dict(name=labels, mode=m, sd=sd, lo=m - 1.96 * sd, hi=m + 1.96 * sd)).to_csv(
        "results/joint_refit_coeff.csv", index=False
    )
    pd.DataFrame(dict(name=names, initial=p0, estimate=p, scaled_gradient=g * scale)).to_csv(
        "results/joint_refit_hyper.csv", index=False
    )
    pd.DataFrame(
        [
            dict(
                method=method,
                start=label,
                backend="Accelerate" if lib else "SciPy",
                setup=prep - start,
                optimization=stop - prep,
                output=time.perf_counter() - stop,
                objective=f,
                n_eval=ans.nfev,
                iterations=ans.nit,
                newton=sum(v[3] + 1 for v in trace),
                gradient=max(abs(g * scale)),
                decrement=dec,
                success=ans.success,
            )
        ]
    ).to_csv("results/fit.csv", index=False)


# Recover marginal means and variances on the full mesh


def recover():
    R = Path("results")

    def restore(k, site, sl, key):
        r, s, rho = p[k : k + 3]
        k2 = 8 / (r * r)
        t = np.sqrt(4 * np.pi * k2) * s / (ev + k2)
        M = site.basis * t
        lower = np.linalg.cholesky(M @ M.T)
        Phi = np.linalg.solve(lower, M)
        assert np.max(abs(Phi @ Phi.T - np.eye(site.n))) < 1.0e-10
        # A maps r to the values at the independent stations used by R.
        # It accounts for the different choice of basis in the two programs.
        dat = pd.read_csv(R / ("sites_" + key + ".csv"))
        ix = dat.site.to_numpy().reshape(12, site.n) - 1
        assert np.all(ix == ix[:1]) and len(set(ix[0])) == site.n
        A = site.left[ix[0]] @ lower
        assert np.max(abs(A @ Phi - U[ix[0]] * t)) < 1.0e-10
        z = np.linalg.solve(A, dat["mode"].to_numpy().reshape(12, site.n).T)
        full = Umesh * t
        W = full @ Phi.T
        mean = (W @ z).T
        # A row of the spatial square root orthogonal to the station space.
        resid = full - W @ Phi
        missing = temporal(rho)[0] * inner(resid, resid)
        var = []
        errs = []
        for month in range(12):
            B = H.TE[month, sl]
            V = T[month][sl, sl] + B @ Si @ B.T
            diag = inner(A @ V, A)
            errs.append(np.max(abs(np.sqrt(diag) - dat.sd.to_numpy().reshape(12, site.n)[month])))
            var.append(missing + inner(W @ V, W))
        print(
            key,
            "maximum retained SD discrepancy",
            max(errs),
            "residual variance range",
            np.min(missing),
            np.max(missing),
            flush=True,
        )
        assert max(errs) < 1.0e-4
        return mean, np.sqrt(np.stack(var)), missing, max(errs)

    h = pd.read_csv(R / "joint_refit_hyper.csv")
    assert h.name.tolist() == names
    p = h.estimate.to_numpy()
    Umesh = np.fromfile(R / "meshbasis.bin").reshape((len(ev), len(ev)), order="F")
    w = np.fromfile(R / "weight.bin")
    assert w.shape == y.shape and np.min(w) > 0
    P, _, Z = prior_beta(p)
    H = Hessian(Cycle(p, False), P, Z, w)
    T, _ = H.T.selected()
    Si = spd3.solve(H.S, np.eye(nc))
    a = restore(0, wsite, slice(0, wsite.n), "shared")
    b = restore(3, vsite, slice(wsite.n, None), "ozone")
    vals = np.stack([np.stack([a[i], b[i]]) for i in (0, 1)])
    assert np.isfinite(vals).all() and (vals[1] > 0).all() and vals.shape == (2, 2, 12, 785)
    vals.tofile(R / "fields.bin")
    np.savez(R / "variance.npz", missing=np.stack([a[2], b[2]]), site_sd_gap=[a[3], b[3]])


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        initialize()
    elif sys.argv[1] == "fields":
        recover()
    else:
        fit(*sys.argv[1:])
