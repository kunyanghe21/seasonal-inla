"""Laplace empirical Bayes for the joint model. Project the two fields exactly.
No finite differences of a fitted model are used by the optimizer. Small local
derivatives (covariance, conditional density) use centered differences."""

import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.optimize as opt
from scipy.special import wrightomega

df = pd.read_csv("data/model3.csv")
basis = pd.read_csv("results/joint_basis.csv").values
ev, U = basis[:, 0], basis[:, 1:].T


def data(training):
    p = df[(df.year.lt(2021) == training) & df.pm.notna()]
    o = df[(df.year.lt(2021) == training) & df.oz.notna()]
    a = pd.concat([p, o])
    X = la.block_diag(*[np.column_stack([np.ones(len(r)), r.values[:, 5:]]) for r in (p, o)])
    return len(p), a, np.r_[p.pm.values - 2, o.oz.values - 3.9], X


np1, obs, y, X = data(True)
np2, test, yt, Xt = data(False)


# Index unique training cells by response, station and month.
def keys(a, n):
    return (a.site.values - 1) + (a.month.values - 1) * 181 + (np.arange(len(a)) >= n) * 2172


keys0, j = np.unique(keys(obs, np1), return_inverse=True)
kt = keys(test, np2)
q = len(keys0)
nc = 18 + 4
isO = np.arange(len(j)) >= np1
year = np.eye(4)[obs.year.values - 2017]
prior = np.array(
    [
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
        309.929,
    ]
)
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
    "precP",
    "precO",
    "iidO",
]
trho = [2, 5, 7]
tpos = [0, 1, 3, 4, 6, 10, 11, 12]


def encode(p):
    u = p.copy()
    u[tpos] = np.log(p[tpos])
    u[trho] = np.arctanh(p[trho])
    return u


def decode(u):
    p = u.copy()
    p[tpos] = np.exp(u[tpos])
    p[trho] = np.tanh(u[trho])
    return p


lam = opt.brentq(lambda x: (1 - np.exp(-x)) / (1 - np.exp(-np.sqrt(2) * x)) - 0.95, 0.1, 15)


def penalty(p):
    # Negative log density in the transformed parameters, up to a constant.
    r = p[[0, 3]]
    s = p[[1, 4]]
    rho = p[trho]
    t = p[[6, 10, 11, 12]]
    return (
        np.sum(-10 * np.log(0.9) / r + np.log(r) - 2 * np.log(0.1) * s - np.log(s))
        + np.sum(lam * np.sqrt(1 - rho) + 0.5 * np.log(1 - rho) - np.log(1 - rho**2))
        + np.sum(0.00005 * t - np.log(t))
        + 5 * np.sum((p[8:10] - 1) ** 2)
    )


def temporal(r):
    h = np.arange(12)
    # Standard stationary AR1 transition precision with a closing edge.
    return (r**h + r ** (12 - h)) / (1 - r**12)


def spatial(r, s):
    k = np.sqrt(8) / r
    W = U * (np.sqrt(4 * np.pi) * k * s / (k * k + ev))
    return W @ W.T


def components(p):
    return [(spatial(*p[k : k + 2]), temporal(p[k + 2])) for k in (0, 3)]


def indices(keys1):
    d = np.abs((keys1 // 181 % 12)[:, None] - (keys0 // 181 % 12)).astype(np.int8)
    i = ((keys1 % 181).astype(np.int32)[:, None] * 181 + keys0 % 181).astype(np.int32)
    m = np.count_nonzero(keys1 < 2172)
    n = np.count_nonzero(keys0 < 2172)
    return d, i, m, n


inds = indices(keys0)


def expand(st, ind=inds):
    d, i, _, _ = ind
    return st[0].ravel()[i] * st[1][d]


def cov(p, ind=inds):
    W, V = components(p)
    _, _, m, n = ind
    K = expand(W, ind)
    K[m:] *= p[9]
    K[:, n:] *= p[9]
    K[m:, n:] += V[0].ravel()[ind[1][m:, n:]] * V[1][ind[0][m:, n:]]
    return K


def prior_beta(p):
    T = p[7] ** la.toeplitz(np.arange(4)) / p[6]
    P = la.block_diag(0.001 * np.eye(18), la.inv(T))
    V = la.block_diag(1000 * np.eye(18), T)
    Z = np.column_stack((X, year * np.where(isO, p[8], 1.0)[:, None]))
    return P, V, Z


def lik(p, eta, pm_extra=1276.212):
    # PM error integrated analytically. Ozone iid modes via omega+log(omega)=z.
    a = 1 / (1 / p[10] + 1 / pm_extra)
    b = 1 / np.sqrt(p[11])
    t = p[12]
    k = 1 / (t * b * b)
    r = y - eta
    v = wrightomega(np.log(k) + k - r[np1:] / b)
    z = v / k
    eps = (1 - z) / (b * t)
    loss = 0.5 * (np1 * np.log(2 * np.pi / a) + a * (r[:np1] @ r[:np1])) + np.sum(
        np.log(b) + (r[np1:] - eps) / b + z + 0.5 * t * eps**2
    )
    score = np.r_[a * r[:np1], (1 - z) / b]
    w = np.r_[np.full(np1, a), t * v / (1 + v)]
    return loss, score, w, np.log1p(v).sum()


def agg(x):
    if x.ndim == 1:
        return np.bincount(j, weights=x, minlength=q)
    return np.stack([agg(v) for v in x.T], axis=1)


def ld(c):
    return 2 * np.log(np.diag(c[0])).sum()


def mode(p, K, Z, P, init, factor, polish=False, pm_extra=1276.212):
    if init is None:
        a = np.zeros(q)
        m = la.lstsq(Z[:, :18], y)[0]
        m = np.r_[m, np.zeros(4)]
    else:
        a, m = init
    x = K @ a

    def value(a, x, m):
        eta = x[j] + Z @ m
        l, g, w, d = lik(p, eta, pm_extra)
        return l + 0.5 * (a @ x + m @ P @ m), g, w, d, eta

    last = False
    for it in range(45):
        f, g, w, d, eta = value(a, x, m)
        out = factor(K, Z, P, w)
        r = agg(g) - a
        s = Z.T @ g - P @ m
        da, dx, dm = out[0](r, s)
        dec = r @ dx + s @ dm
        if abs(dec) < 1.0e-15 and (not polish or last or abs(dec) < 1.0e-20):
            return f, g, w, d, eta, a, m, out, it, dec
        last = abs(dec) < 1.0e-15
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
