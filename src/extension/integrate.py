"""Hyperparameter integration with both Gaussian precisions free.

Integrate the variance split analytically. The remaining 13-dimensional
integrand uses the same latent Laplace approximation as the timed experiments.
Each independently randomized Sobol net is one integration replicate.
"""

import time
from pathlib import Path

import likelihood as base
import numpy as np
import pandas as pd
from likelihood import (
    agg,
    decode,
    encode,
    kt,
    ld,
    names,
    nc,
    np2,
    penalty,
    prior_beta,
    yt,
)
from scipy.integrate import quad
from scipy.special import kve, logsumexp, ndtri
from scipy.stats import chi2, multivariate_t, qmc
from solvers import Cycle, factor, mode, predict, scale
from solvers import cycle_objective as evaluate

R = Path("results")
c = 1276.212
rate = 0.00005
labels = names.copy()
labels[10] = "effective"


def combined_logpdf(a):
    # K_nu evaluated with its exponential factor removed.
    z = 2 * rate * a
    return np.log(4 * rate * rate * a) - 2 * z + np.log(kve(0, z) + kve(1, z))


def conditional_logpdf(a):
    if a >= c:
        return -np.inf
    v = 1 - a / c
    return np.log(rate) - rate * a / v - 2 * np.log(v)


def check_prior():
    def integral(a):
        # x = log(tau_p/tau_1). Direct quadrature in the log ratio.
        def fun(x):
            d = np.exp(x) + np.exp(-x) + 2
            return rate**2 * a * d * np.exp(-rate * a * d)

        return quad(fun, -60, 60, epsabs=1e-18, epsrel=1e-10)[0]

    p = np.array([0.2, 1.0, 8.3, 50.0, 500.0, 5000.0, 20000.0])
    ref = np.array([integral(a) for a in p])
    ana = np.exp(combined_logpdf(p))
    np.testing.assert_allclose(ref, ana, atol=1e-16, rtol=1e-9)
    norm = quad(lambda x: np.exp(combined_logpdf(np.exp(x)) + x), -50, 20, epsabs=1e-10)[0]
    assert abs(norm - 1) < 1.0e-9
    pd.DataFrame(dict(precision=p, analytic=ana, integral=ref, norm=norm)).to_csv(
        R / "joint_prior_audit.csv", index=False
    )


def center():
    h = pd.read_csv(R / "model3_hyper.csv")
    h = h[h.run.str.contains("-A-site")].iloc[:13]
    assert list(h.name) == names
    return h.estimate.to_numpy()


def proposal():
    p = center()
    u = encode(p)
    value, grad, init, _, _ = evaluate(u)
    H = np.zeros((13, 13))
    eps = 0.001
    for k in range(13):
        step = np.zeros(13)
        step[k] = scale[k] * eps
        a = evaluate(u + step, init)[1]
        b = evaluate(u - step, init)[1]
        H[:, k] = (a - b) / (2 * step[k])
    skew = np.max(abs((H - H.T) * np.outer(scale, scale)))
    H = (H + H.T) / 2
    assert np.min(np.linalg.eigvalsh(H)) > 0 and skew < 0.001
    S = np.linalg.inv(H)
    # Derivative of log effective precision wrt log free PM precision.
    J = np.ones(13)
    J[10] = 1 / (1 + p[10] / c)
    u[10] += np.log(J[10])
    cov = S * np.outer(J, J)
    print("Hessian skew", skew, "proposal SD", np.sqrt(cov.diagonal()), flush=True)
    df = pd.DataFrame(cov, columns=labels)
    df.insert(0, "center", u)
    df.to_csv(R / "joint_proposal.csv", index=False)
    return u, cov


def value(u, init=None):
    p = decode(u)
    cy = Cycle(p, False)
    P, V, Z = prior_beta(p)
    f, g, w, d, eta, x, m, H, it, dec = mode(p, cy, P, Z, init, np.inf)
    nll = f + 0.5 * (d + H.T.ld - cy.logprior + ld(H.S) + np.linalg.slogdet(V)[1])
    logpost = -nll - penalty(p)
    # Replace the working exponential prior on a with each induced density.
    common = logpost - (np.log(rate) - rate * p[10])
    lfull = common + combined_logpdf(p[10])
    lfix = common + conditional_logpdf(p[10])
    loc = predict(p, agg(g), m)
    assert np.isfinite(lfull) and np.isfinite(loc).all()
    return lfull, lfix, loc, m, it, dec


def sample(mu, S, n, seed):
    # Deterministic mixture. Half the points use the local t at the mode.
    # The second component covers the lower-precision annual tail seen in a
    # separate 256-point pilot (seed 671000; not used in reported estimates).
    z = qmc.Sobol(d=15, scramble=True, seed=seed).random_base2(n)
    assert z.min() > 0 and z.max() < 1
    U = np.zeros((len(z), 13))
    weights = []
    for step, nu in [(0, 20), (1, 12)]:
        center0 = mu.copy()
        scl = np.ones(13)
        if step:
            center0[[6, 7]] += [-0.65, 0.30]
            scl[[6, 7]] = [1.45, 1.5]
        shape = S * np.outer(scl, scl)
        use = (z[:, 0] > 0.5) == bool(step)
        assert sum(use) == len(z) // 2
        std = ndtri(z[use, 1:14]) / np.sqrt(chi2.ppf(z[use, 14, None], df=nu) / nu)
        U[use] = center0 + std @ np.linalg.cholesky(shape).T
        weights.append(multivariate_t(loc=center0, shape=shape, df=nu))
    lp = np.logaddexp(*(obj.logpdf(U) for obj in weights)) - np.log(2.0)
    return U, lp


def run_batch(U, lp, batch):
    rows = []
    locs = []
    coeff = []
    start = time.perf_counter()
    for i, u in enumerate(U):
        full, fix, loc, m, it, dec = value(u)
        rows.append([batch, i, lp[i], full, fix, it, dec, *decode(u)])
        locs.append(loc)
        coeff.append(m)
        if (i + 1) % 128 == 0:
            print(
                "net",
                batch,
                "nodes",
                i + 1,
                "elapsed",
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    result = pd.DataFrame(
        rows,
        columns=["batch", "point", "logq", "full", "fixed", "iterations", "decrement", *labels],
    )
    out = {}
    for name in ["full", "fixed"]:
        z = result[name] - result.logq
        w = np.exp(z - logsumexp(z)).to_numpy()
        result["w_" + name] = w
        loc = w @ np.asarray(locs)
        out[name] = (loc, w @ np.asarray(coeff))
        print(
            "result",
            name,
            batch,
            "ESS",
            round(1 / (w @ w), 2),
            "top",
            round(max(w), 4),
            "loadings",
            w @ result[["yearcopy", "fieldcopy"]].to_numpy(),
            "year",
            w @ result.yearprec,
            w @ result.yearrho,
            "score",
            np.sqrt(np.mean((loc[:np2] - yt[:np2]) ** 2)),
            flush=True,
        )
    return result, out


def launch(args):
    mu, S, n, b = args
    U, lp = sample(mu, S, n, 671200 + b)
    return run_batch(U, lp, b + 1)


def draw_nodes(logn=9, batches=8, jobs=3):
    from concurrent.futures import ProcessPoolExecutor

    check_prior()
    mu, S = proposal()
    nodes = []
    predictions = []
    betas = []
    work = [(mu, S, logn, b) for b in range(batches)]
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        for b, (node, data) in enumerate(executor.map(launch, work)):
            nodes.append(node)
            predictions.append(
                pd.DataFrame(
                    dict(
                        batch=b + 1,
                        row=np.arange(len(kt)),
                        full=data["full"][0],
                        fixed=data["fixed"][0],
                    )
                )
            )
            betas.append(
                pd.DataFrame(
                    dict(
                        batch=b + 1,
                        row=np.arange(nc),
                        full=data["full"][1],
                        fixed=data["fixed"][1],
                    )
                )
            )
            pd.concat(nodes, ignore_index=True).to_csv(R / "joint_integral.csv", index=False)
            pd.concat(predictions, ignore_index=True).to_csv(
                R / "joint_integral_pred.csv", index=False
            )
            pd.concat(betas, ignore_index=True).to_csv(
                R / "joint_integral_coeff.csv", index=False
            )


def dense_value(u):
    p = decode(u)
    K = base.cov(p)
    P, V, Z = prior_beta(p)
    f, g, w, d, eta, a, m, out, it, dec = base.mode(
        p, K, Z, P, None, factor, polish=True, pm_extra=np.inf
    )
    _, L, S, _, _, J, r = out
    assert J is not None
    nll = f + 0.5 * (d + ld(L) + np.log(r).sum() + ld(S) + np.linalg.slogdet(V)[1])
    common = -nll - penalty(p) - (np.log(rate) - rate * p[10])
    loc = predict(p, agg(g), m)
    return common + combined_logpdf(p[10]), common + conditional_logpdf(p[10]), loc, m, it, dec


def execute(fun, U):
    start = time.perf_counter()
    ans = [fun(u) for u in U]
    full, fixed, loc, m, it, dec = [np.asarray(t) for t in zip(*ans)]
    elapsed = time.perf_counter() - start
    assert all(np.isfinite(v).all() for v in (full, fixed, loc, m, it, dec))
    assert max(abs(dec)) < 1e-12
    return elapsed, dict(full=full, fixed=fixed, loc=loc, m=m, it=it)


def integrate(ans, P, lp):
    start = time.perf_counter()
    means = {}
    for name in ("full", "fixed"):
        z = ans[name] - lp
        w = np.exp(z - logsumexp(z))
        means[name] = [
            w,
            np.einsum("i,ij->j", w, P),
            np.einsum("i,ij->j", w, ans["loc"]),
            np.einsum("i,ij->j", w, ans["m"]),
        ]
    return time.perf_counter() - start, means


def paired(g, idx, block=32):
    P = g[labels].to_numpy()
    U = np.stack([encode(p) for p in P])
    lp = g.logq.to_numpy()
    assert len(g) % (2 * block) == 0
    rows = []
    parts = [[], []]
    for j in range(0, len(g), block):
        first = (j // block + idx - 1) % 2
        for order, k in enumerate([first, 1 - first]):
            elapsed, ans = execute([dense_value, value][k], U[j : j + block])
            parts[k].append(ans)
            rows.append(
                dict(
                    batch=idx,
                    point=j,
                    count=block,
                    method=["dense", "cycle"][k],
                    order=order + 1,
                    elapsed=elapsed,
                    aggregation=0.0,
                    newton=int(sum(ans["it"] + 1)),
                )
            )
        a, b = parts[0][-1], parts[1][-1]
        df = max(abs(a["full"] - b["full"]))
        dx = np.max(abs(a["loc"] - b["loc"]))
        print(
            "pair",
            idx,
            j,
            "dense,cycle",
            *(
                round(r["elapsed"], 3)
                for r in sorted(rows[-2:], key=lambda r: r["method"], reverse=True)
            ),
            "objective",
            df,
            "location",
            dx,
            flush=True,
        )
        if df > 1e-5 or dx > 1e-4:
            raise ValueError("incompatible conditional outputs")
    allans = [{k: np.concatenate([v[k] for v in part]) for k in part[0]} for part in parts]
    summary = []
    times = pd.DataFrame(rows)
    for k in [0, 1]:
        elapsed, means = integrate(allans[k], P, lp)
        times.loc[times.index[times.method == ["dense", "cycle"][k]][-1], "aggregation"] = elapsed
        summary.append(means)
    a, b = allans
    points = pd.DataFrame(
        dict(
            batch=idx,
            point=g.point.to_numpy(),
            dense=a["full"],
            cycle=b["full"],
            fixed_dense=a["fixed"],
            fixed_cycle=b["fixed"],
            location_gap=abs(a["loc"] - b["loc"]).max(1),
            mode_gap=abs(a["m"] - b["m"]).max(1),
            max_ref=abs(g.full.to_numpy() - b["full"]),
        )
    )
    results = {}
    for name in ("full", "fixed"):
        for i, var in enumerate(("weight", "hyper", "location", "coeff")):
            z = np.stack([s[name][i] for s in summary])
            assert np.max(np.abs(z[0] - z[1])) < 1e-5
            results[name + "_" + var] = z
    return times, points, results


def compare():
    nodes = pd.read_csv(R / "joint_integral.csv")
    assert len(nodes) == 4096 and nodes.batch.nunique() == 8
    times = []
    points = []
    results = []
    for idx, g in nodes.groupby("batch"):
        t, p, z = paired(g, int(idx))
        times.append(t)
        points.append(p)
        results.append(z)
        pd.concat(times, ignore_index=True).to_csv(R / "quadrature_time.csv", index=False)
        pd.concat(points, ignore_index=True).to_csv(R / "quadrature_points.csv", index=False)
        np.savez_compressed(
            R / "quadrature_summary.npz", **{k: np.stack([r[k] for r in results]) for k in z}
        )
        print("completed", idx, t.groupby("method").elapsed.sum().to_dict(), flush=True)


if __name__ == "__main__":
    draw_nodes()
    compare()
