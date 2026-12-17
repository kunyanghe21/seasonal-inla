"""Cyclic block Gaussian elimination. The last separator is January."""

import warnings

import model as s
import numpy as np
import scipy.linalg as la

import spd3 as sp


def ar(h):
    return (
        (1 + h * h) / (1 - h * h),
        -h / (1 - h * h),
        2 * np.log1p(-(h**12)) - 12 * np.log1p(-h * h),
    )


def cyclic(D, E, G, a, c, b, rhs, inv=False):
    # Diagonal time blocks D and coupling E to a common Gaussian block G.
    # Input arrays D, b may be overwritten. Month zero closes the ring.
    n, g = E.shape[1:]
    c = np.broadcast_to(c, (n,))
    k = n + g
    D[:, np.arange(n), np.arange(n)] += a
    T = np.empty((k, k))
    T[:n, :n] = D[0]
    T[n:, n:] = G
    T[:n, n:] = E[0]
    T[n:, :n] = E[0].T
    t = np.r_[b[0], rhs]
    ld = 0.0
    elim = 0.0
    aux = []
    F = np.zeros((n, k))
    ix = np.arange(n)
    F[ix, ix] = c
    for i in range(1, 12):
        F[:, n:] += E[i]
        if i == 11:
            F[ix, ix] += c
        L = sp.chol(D[i].T, True)
        ld += s.ld(L)
        R = sp.invert(L, True)
        z = R @ b[i]
        if inv:
            elim += b[i] @ z
        B = R @ F
        T -= F.T @ B
        t -= F.T @ z
        if i < 11:
            R *= c
            D[i + 1] -= c[:, None] * R
            b[i + 1] -= c * z
        if not inv:
            aux.append((R, B, z))
        F = -c[:, None] * B
    L = sp.chol(T.T, True)
    ld += s.ld(L)
    if inv:
        S = sp.invert(L, True)
        return S @ t, S, ld, np.r_[t, elim]
    z = sp.solve(L, t)
    dx = np.empty((12, n))
    dx[0] = z[:n]
    for i in range(11, 0, -1):
        R, B, e = aux[i - 1]
        dx[i] = e - B @ z
        if i < 11:
            dx[i] -= R @ dx[i + 1]
    return dx, z[n:], ld


# Only construct the matrices for the selected shared field.
if s.monthly:
    warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
    assert s.monthly
    n = s.n

    def span(site):
        u, d, v = la.svd(s.U[site], full_matrices=False)
        k = (d > max(len(d), len(s.ev)) * np.finfo(float).eps * d.max()).sum()
        V = v[:k].copy()
        B = s.U[site] @ V.T
        assert np.max(abs(B @ V - s.U[site])) < 1e-10

        def root(p):
            k2 = 8 / p[0] ** 2
            L = V * (np.sqrt(4 * np.pi * k2) * p[1] / (k2 + s.ev))
            return B @ np.linalg.cholesky(L @ L.T)

        return int(k), root

    i, field = span(s.sites)
    j, ozone = span(s.sites[n:])
    d = i + j
    groups = [np.flatnonzero(s.m == m) for m in range(12)]
    o3 = [np.flatnonzero((s.m == m) & (s.keys0 >= 2172)) for m in range(12)]
    ec = []
    for idx in o3:
        G = s.BB[np.ix_(s.sites[idx], s.sites[idx])]
        a, B = la.eigh(G)
        h = a > np.max(a) * len(a) * np.finfo(float).eps
        F = B[:, h] * np.sqrt(a[h] * s.copyvar)
        assert np.max(abs(F @ F.T - s.copyvar * G)) < 1.0e-18
        ec.append(F)

    def solve(p, init=None):
        P, PV, Z = s.prior_beta(p)
        a, c, ld1 = ar(p[2])
        b, h, ld2 = ar(p[5])
        diag = np.r_[np.full(i, a), np.full(j, b)]
        edge = np.r_[np.full(i, c), np.full(j, h)]
        ldq = i * ld1 + j * ld2 - np.linalg.slogdet(PV)[1]
        B = np.zeros((s.q, d))
        B[:, :i] = field(p[:2])
        B[n:, :i] *= p[9]
        B[n:, i:] = ozone(p[3:6])
        eta = s.y.copy() if init is None else init.copy()
        if len(eta) != len(s.y):
            raise ValueError("wrong size")
        for it in range(35):
            l, g, w, _ = s.lik(p, eta)
            W = s.agg(w)
            E = s.agg(w[:, None] * Z)
            score = g + w * eta
            y = s.agg(score)
            T = P + Z.T @ (w[:, None] * Z)
            u = Z.T @ score
            D = np.empty((12, d, d))
            A = np.empty((12, d, len(P)))
            v = np.empty((12, d))
            recover = []
            lde = 0.0
            for m, (idx, oz, F) in enumerate(zip(groups, o3, ec)):
                X = B[idx]
                D[m] = X.T @ (W[idx, None] * X)
                A[m] = X.T @ E[idx]
                v[m] = X.T @ y[idx]
                # Conditional copy covariance before reintroducing the two fields.
                C = sp.chol(np.eye(F.shape[1]) + F.T @ (W[oz, None] * F))
                lde += s.ld(C)
                R = F @ sp.solve(C, F.T)
                g1 = W[oz, None] * B[oz]
                G = np.column_stack((g1, E[oz], y[oz]))
                RG = R @ G
                H = G.T @ RG
                D[m] -= H[:d, :d]
                A[m] -= H[:d, d:-1]
                v[m] -= H[:d, -1]
                T -= H[d:-1, d:-1]
                u -= H[d:-1, -1]
                recover.append(R)
            x, z, ld = cyclic(D, A, T, diag, edge, v, u)
            loc = np.empty(s.q)
            qerr = 0.0
            for m, (idx, oz, R) in enumerate(zip(groups, o3, recover)):
                loc[idx] = B[idx] @ x[m]
                y0 = y[oz] - W[oz] * loc[oz] - E[oz] @ z
                eps = R @ y0
                qerr += eps @ (y0 - W[oz] * eps)
                loc[oz] += eps
            neweta = loc[s.j] + Z @ z
            err = np.max(abs(eta - neweta))
            if not np.isfinite(err):
                raise ValueError("nonfinite Newton step")
            if err < 2.0e-10:
                qx = diag * x + edge * (np.roll(x, 1, 0) + np.roll(x, -1, 0))
                f = (
                    s.lik(p, neweta)[0]
                    + 0.5 * (np.vdot(qx, x) + z @ P @ z + qerr + ld + lde - ldq)
                    + s.penalty(p)
                )
                return f, (x, z), neweta, it
            eta = neweta
        raise ValueError(("Newton did not converge", err))
else:
    warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
    assert not s.monthly

    def idx(q):
        return s.obs.site.values[q] - 1, s.obs.month.values[q] - 1

    ip, mp = idx(slice(None, s.np1))
    io, mo = idx(slice(s.np1, None))
    spm, jp = np.unique(ip, return_inverse=True)
    soz, jo = np.unique(io, return_inverse=True)
    yp, yo = s.y[: s.np1], s.y[s.np1 :]
    Xp = np.column_stack((s.X[: s.np1, :9], s.year[: s.np1]))
    Xo = np.column_stack((s.year[s.np1 :], s.X[s.np1 :, 9:]))

    def rows(B):
        u, d, v = la.svd(B, full_matrices=False)
        k = (d > d[0] * max(B.shape) * np.finfo(float).eps).sum()
        return np.ascontiguousarray(u[:, :k]), np.ascontiguousarray(v[:k])

    # Orthonormal coordinates spanning ozone site interpolation values.
    O, Zo = rows(s.U[soz])
    r = len(Zo)
    # Nested orthonormal coordinates for the PM field. Independent rotations
    # of the two sets of sites need not agree.
    _, Zv = rows(s.U[spm])
    d = len(Zv)
    _, Zres = rows(s.U[soz] - (s.U[soz] @ Zv.T) @ Zv)
    Zw = la.qr(np.vstack((Zv, Zres)).T, mode="economic")[0].T
    P = s.U[spm] @ Zw.T
    assert np.max(abs(P[:, d:])) < 1e-10
    P = P[:, :d].copy()
    OP = O.T @ s.U[soz] @ Zw.T
    OV = O.T @ s.U[soz] @ Zo.T
    Ecopy = O.T @ s.BB[np.ix_(soz, soz)] @ O
    assert (
        max(
            np.max(abs(P @ Zw[:d] - s.U[spm])),
            np.max(abs(O @ OP @ Zw - s.U[soz])),
            np.max(abs(O @ OV @ Zo - s.U[soz])),
        )
        < 1e-10
    )

    def root(Z, h):
        k2 = 8 / h[0] ** 2
        B = Z * (np.sqrt(4 * np.pi * k2) * h[1] / (k2 + s.ev))
        return np.linalg.cholesky(B @ B.T)

    def groupmom(X, w, j, m, n):
        l = m * n + j
        W = np.bincount(l, w, minlength=12 * n).reshape(12, n)
        A = np.stack([np.bincount(l, w * x, minlength=12 * n) for x in X.T], 1).reshape(12, n, -1)
        return W, A

    wp, ap = groupmom(np.column_stack((Xp, yp)), np.ones(len(ip)), jp, mp, len(spm))
    pXX = Xp.T @ Xp
    pXy = Xp.T @ yp
    pyy = yp @ yp
    m0 = np.r_[np.zeros(4), la.lstsq(Xo[:, 4:], yo)[0]]

    def pm(p):
        Q = root(Zw, p[:2])
        B = P @ Q[:d, :d]
        tau = p[10]
        a, c, ld = ar(p[2])
        Y = p[7] ** la.toeplitz(np.arange(4)) / p[6]
        g = la.block_diag(0.001 * np.eye(9), la.inv(Y))
        ldq = ld * d + np.linalg.slogdet(g)[1]
        A = tau * (B.T @ ap)
        D = (tau * B.T) @ (wp[:, :, None] * B)
        h, S, ldh, t = cyclic(
            D, A[:, :, :-1], tau * pXX + g, a, c, A[:, :, -1].copy(), tau * pXy, True
        )
        # Elimination also changes the constant term of the full quadratic.
        # h.T t alone omits the eliminated part. Accumulate it inside cyclic.
        value = 0.5 * (
            len(ip) * np.log(2 * np.pi / tau) + tau * pyy - h @ t[:-1] - t[-1] + ldh - ldq
        )
        M = p[9] * (OP @ Q)
        F = np.zeros((r + 4, len(h)))
        F[:r, :d] = M[:, :d]
        F[r:, -4:] = np.eye(4) * p[8]
        mu = F @ h
        W = (F @ S) @ F.T
        W[:r, :r] += s.temporal(p[2])[0] * (M[:, d:] @ M[:, d:].T) + s.copyvar * Ecopy
        W[r:, r:] += np.eye(4) * s.copyvar
        L = np.linalg.cholesky((W + W.T) * 0.5)
        return value, mu, L

    def solve(p, init=None):
        val, mu, L = pm(p)
        V = (O @ OV) @ root(Zo, p[3:5])
        a, c, ld = ar(p[5])
        # Avoid inverting a nearly deterministic copy by whitening its residual.
        B = np.zeros((len(soz), r + 13))
        B[:, : r + 4] = O @ L[:r]
        C = la.block_diag(L[r:, :], np.eye(9))
        base = (O @ mu[:r])[jo] + Xo[:, :4] @ mu[r:]
        ldq = ld * r + 9 * np.log(0.001)
        pri = np.r_[np.ones(r + 4), np.full(9, 0.001)]
        b = 1.0 / np.sqrt(p[11])

        def value(x, m):
            eta = base + (B @ m)[jo] + Xo @ (C @ m) + (x @ V.T)[mo, jo]
            v = (eta - yo) / b
            with np.errstate(over="ignore"):
                e = np.exp(v)
            qx = x * a + c * (np.roll(x, 1, 0) + np.roll(x, -1, 0))
            cost = np.sum(e - v + np.log(b)) + 0.5 * (np.vdot(qx, x) + m @ (pri * m))
            return cost, (1 - e) / b, e / (b * b), qx, eta

        x, m = np.zeros((12, r)), np.zeros(r + 13)
        lkey = mo * len(soz) + jo
        for it in range(40):
            if it == 0:
                # Start from a Gaussian working likelihood centered at each
                # datum or at a supplied predictor. This avoids overflow when
                # the PM conditional mean is far from the ozone observations.
                eta = yo if init is None else init
                e = np.exp((eta - yo) / b)
                w = e / (b * b)
                g = (1 - e) / b + w * (eta - base)
                qx = 0.0
            else:
                f, g, w, qx, eta = value(x, m)
            W, A = groupmom(Xo, w, jo, mo, len(soz))
            Ac = A @ C
            Vw = V.T * W[:, None, :]
            D = Vw @ V
            E = Vw @ B + V.T @ Ac
            BC = B.T @ Ac.sum(0)
            H = (
                B.T @ (W.sum(0)[:, None] * B)
                + BC
                + BC.T
                + C.T @ (Xo.T @ (w[:, None] * Xo)) @ C
                + np.diag(pri)
            )
            gy = np.bincount(lkey, g, minlength=12 * len(soz)).reshape(12, len(soz))
            gx = gy @ V - qx
            gm = B.T @ gy.sum(0) + C.T @ (Xo.T @ g) - pri * m
            dx, dm, ldh = cyclic(D, E, H, a, c, gx.copy(), gm)
            if it == 0:
                x = dx
                m = dm
                continue
            dec = dm @ gm + np.vdot(dx, gx)
            if not np.isfinite(dec) or dec < -1.0e-10:
                raise ValueError(("decrement", dec))
            if dec < 1e-15:
                return val + f + 0.5 * (ldh - ldq) + s.penalty(p), (x, m), eta, it
            for step in 2.0 ** -np.arange(28):
                if (
                    dec < 1.0e-6
                    or value(x + step * dx, m + step * dm)[0] <= f - 0.01 * step * dec
                ):
                    x = x + step * dx
                    m = m + step * dm
                    break
            else:
                raise ValueError("line search")
        raise ValueError(("step limit", dec, it))
