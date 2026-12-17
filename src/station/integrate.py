"""Shared Sobol quadrature, moment matching and independent validation."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import conditional as g
import model as s
import numpy as np
import pandas as pd
import scipy.linalg as la
from model import predict
from scipy import stats
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from scipy.special import gammaincinv, logsumexp, ndtri
from scipy.stats import qmc

out = s.folder / "results"


def read_fit(id):
    f = out / id
    p = pd.read_csv(f / "fit.csv")[s.names].iloc[0].to_numpy()
    return (
        s.encode(p),
        np.load(f / "cov.npy"),
        np.load(f / "details.npz")["obs"][0 if s.monthly else s.np1 :],
    )


def proposal():
    if s.monthly:
        m, V, e = read_fit("month")
        return [(m, V, e, 10.0)]
    m0, V0, e0 = read_fit("near")
    m1, V1, e1 = read_fit("negative")
    return [(m0, V0, e0, 10.0), (m1, V1, e1, 10.0)]


def summarize(d):
    x = d.fieldcopy.values
    z = d.log_weight.values
    w = np.exp(z - logsumexp(z))
    ix = x.argsort()
    mu = x @ w
    qs = np.interp([0.025, 0.5, 0.975], np.cumsum(w[ix]) - 0.5 * w[ix], x[ix])
    return dict(
        n=len(d),
        ess=1 / (w @ w),
        max_weight=w.max(),
        r_ess=1 / len(d) / (w @ w),
        log_integral=logsumexp(z) - np.log(len(d)),
        mean=mu,
        sd=np.sqrt(w @ ((x - mu) ** 2)),
        lower=qs[0],
        median=qs[1],
        upper=qs[2],
        prob_negative=w[x < 0].sum(),
        prob_below_half=w[x < -0.50].sum(),
        prob_above_journal=w[x > 0.348].sum(),
        year_mean=d.yearcopy @ w,
        yearrho=d.yearrho @ w,
        yearprec=d.yearprec @ w,
    )


def process(tag):
    dest = out / tag
    tabs = [pd.read_csv(f) for f in sorted(dest.glob("batch*.csv"))]
    assert len(tabs) == len({d.seed[0] for d in tabs})
    df = pd.concat(tabs, ignore_index=True)
    rec = [dict(which=int(t.batch.iloc[0]), **summarize(t)) for t in tabs]
    rec.append(dict(which="all", **summarize(df)))
    if len(tabs) > 1:
        r = pd.DataFrame([summarize(df[df.batch.ne(j)]) for j in df.batch.unique()])
        se = r.std(ddof=0) * np.sqrt(len(tabs) - 1)
        rec.append(dict(which="jackknife", **se))
    q = pd.DataFrame(rec)
    q.to_csv(dest / "summary.csv", index=False)
    print(q.tail(2).T)


year = np.array([6, 7, 8])
other = np.array([9, 0, 1, 2, 3, 4, 5, 10, 11])


def base():
    prop = proposal()
    return [(m, S, e, 18.0, 6.0) for m, S, e, df in prop]


def sample(logn, seed, prop):
    U = []
    orig = []
    for k, (m, S, e, df, dfy) in enumerate(prop):
        a = qmc.Sobol(14, scramble=True, seed=seed + 104729 * k).random_base2(logn)
        v = np.empty((len(a), len(m)))
        for idx, f, i in [(other, df, 12), (year, dfy, 13)]:
            L = np.linalg.cholesky(S[np.ix_(idx, idx)])
            scale = np.sqrt(f / (2 * gammaincinv(0.5 * f, a[:, i])))
            v[:, idx] = m[idx] + (ndtri(a[:, idx]) * scale[:, None]) @ L.T
        U.append(v)
        orig.extend([k] * len(v))
    U = np.vstack(U)

    def pdf(m, S, e, df, dfy):
        return sum(
            stats.multivariate_t.logpdf(U[:, idx], m[idx], S[np.ix_(idx, idx)], f)
            for idx, f in [(other, df), (year, dfy)]
        )

    lq = logsumexp(np.array([pdf(*p) for p in prop]), axis=0) - np.log(len(prop))
    return U, np.array(orig), lq


prop = None


def setup():
    global prop
    prop = base()


def part(arg):
    # Regeneration from one seed per scramble gives the same mixture points,
    # irrespective of task scheduling and number of workers.
    batch, lo, hi, seed, logn = arg
    U, k, lp = sample(logn, seed, prop)
    rows = []
    for j in range(lo, hi):
        p = s.decode(U[j])
        h = int(k[j])
        try:
            val, _, eta, it = g.solve(p, prop[h][2])
        except (ValueError, np.linalg.LinAlgError):
            val, _, eta, it = g.solve(p)
        assert np.isfinite(val) and np.isfinite(eta).all()
        rows.append([s.geom, batch, seed, j, h, *p, val, lp[j], -val - lp[j], it])
    return rows


def sample_batches(args):
    assert s.geom == "779"
    assert 1 <= args.workers <= 6
    dest = s.folder / "results" / args.tag
    dest.mkdir(parents=True, exist_ok=False)
    n = (1 if s.monthly else 2) * 2**args.logn
    items = [
        (i, j, min(n, j + 256), args.seed + i, args.logn)
        for i in range(args.batches)
        for j in range(0, n, 256)
    ]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup) as pool:
        record = []
        for jj, block in enumerate(pool.map(part, items)):
            record.extend(block)
            if len(record) == n:
                batch = items[jj][0]
                t = pd.DataFrame(
                    record,
                    columns=[
                        "geom",
                        "batch",
                        "seed",
                        "j",
                        "component",
                        *s.names,
                        "objective",
                        "proposal",
                        "log_weight",
                        "steps",
                    ],
                )
                assert t.batch.eq(batch).all() and np.array_equal(t.j, np.arange(n))
                t.to_csv(dest / f"batch{batch:02d}.csv", index=False, float_format="%.17g")
                print("Completed scramble", batch, flush=True)
                record = []
    assert not record
    process(args.tag)


# Construct and verify the reduced rule


def average(w, x):
    assert np.isfinite(w).all() and np.isfinite(x).all()
    y = np.einsum("i,ij->j", w, x, optimize=False)
    assert np.isfinite(y).all()
    return y


def features(q, w):
    x = q[s.names].to_numpy()

    def norm(x):
        u = x - average(w, x)
        return u / np.sqrt(average(w, u * u))

    u = norm(x)
    a, b = np.triu_indices(len(s.names))
    second = norm(u[:, a] * u[:, b])
    v = np.stack([s.inla_theta(y) for y in x])
    # The last two entries are the two loadings on their original scale.
    internal = norm(v[:, :10])
    g = x[:, 9]
    idx = np.argsort(g)
    # Use empirical quantiles rather than fixed, data-independent tails
    # so both the January and monthly designs cover their supports.
    c = np.r_[0.025, np.arange(0.1, 1.0, 0.1), 0.975]
    cuts = np.unique(np.r_[np.interp(c, np.cumsum(w[idx]) - 0.5 * w[idx], g[idx]), 0.0])
    G = (g[:, None] <= cuts).astype(float)
    return np.column_stack((np.ones(len(q)), u, second, internal, G)), v


def read(tag):
    q = pd.concat(
        [pd.read_csv(f) for f in sorted((s.folder / "results" / tag).glob("batch*.csv"))],
        ignore_index=True,
    )
    assert len(q) > 0 and q.geom.eq(int(s.geom)).all()
    assert abs(q.log_weight + q.objective + q.proposal).max() < 1.0e-8
    w = np.exp(q.log_weight.to_numpy() - logsumexp(q.log_weight.to_numpy()))
    return q, w


def compress(tag):
    t0 = time.perf_counter()
    q, w = read(tag)
    X, v = features(q, w)
    rng = np.random.default_rng(671000)
    # An arbitrary reproducible objective. It contains no outcome data.
    # R-INLA 25.10.19 screens *even supplied* points at a log drop
    # of log(999) before combining marginals. Give that threshold a
    # numerical margin. The target moments still use every sample.
    mode = "month" if tag == "m_confirm" else "negative"
    val = pd.read_csv(s.folder / "results" / mode / "fit.csv").objective.iloc[0]
    delta = q.objective.to_numpy() - val
    eligible = delta < 6.75
    target = average(w, X)
    ans = linprog(
        rng.random(len(q))[eligible],
        A_eq=csc_matrix(X[eligible].T),
        b_eq=target,
        bounds=(0.0, 0.020),
        method="highs-ds",
        options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9},
    )
    assert ans.success, ans.message
    weights = np.zeros(len(q))
    weights[eligible] = ans.x
    j = weights > 1.0e-10
    a = weights[j] / weights[j].sum()
    dif = max(abs(average(a, X[j]) - average(w, X)))
    assert dif < 2e-8 and min(a) > 0
    z = pd.DataFrame(v[j], columns=["theta" + str(k + 1) for k in range(12)])
    z["weight"] = a
    root = s.folder / "results" / tag
    z.to_csv(root / "design.csv", index=False, float_format="%.17g")
    tup = q.loc[
        j, ["batch", "j", "component", "fieldcopy", "objective", "proposal", "log_weight"]
    ].copy()
    tup["mass"] = a
    tup.to_csv(root / "indices.csv", index=False, float_format="%.17g")
    print(
        len(q),
        sum(eligible),
        X.shape[1],
        sum(j),
        max(a),
        max(delta[j]),
        dif,
        time.perf_counter() - t0,
        flush=True,
    )


def check_rule(top):
    samples = pd.concat([pd.read_csv(f) for f in sorted(top.glob("batch*.csv"))])
    q = pd.read_csv(top / "indices.csv")
    r = pd.read_csv(top / "design.csv")
    i = samples.set_index(["batch", "j"]).loc[pd.MultiIndex.from_frame(q[["batch", "j"]])]
    assert len(q) == len(r) == len(i) and len(r.drop_duplicates()) == len(r)
    mode = "month" if top.name == "m_confirm" else "negative"
    origin = pd.read_csv(top.parent / mode / "fit.csv").objective.iloc[0]
    assert (q.objective - origin).max() < 6.75 < np.log(999.0)
    np.testing.assert_allclose(
        q[["objective", "fieldcopy"]], i[["objective", "fieldcopy"]], atol=1e-11
    )
    p = [
        "precPM",
        "precO",
        "range1",
        "sd1",
        "rho1",
        "range2",
        "sd2",
        "rho2",
        "yearprec",
        "yearrho",
        "fieldcopy",
        "yearcopy",
    ]
    x = samples[p].to_numpy()
    small = i[p].to_numpy()
    z = np.exp(samples.log_weight.values - logsumexp(samples.log_weight.values))
    w = r.weight.values
    assert np.all(w > 0) and abs(w.sum() - 1) < 1.0e-11 and w.max() < 0.0200001

    def transform(t):
        h = t.copy()
        for k in (0, 1, 2, 3, 5, 6, 8):
            h[:, k] = np.log(t[:, k])
        for k in (4, 7, 9):
            h[:, k] = np.log1p(t[:, k]) - np.log1p(-t[:, k])
        return h

    np.testing.assert_allclose(transform(small), r.values[:, :12], atol=1e-10)

    def avg(t, v):
        return np.sum(t * v[:, None], axis=0)

    a, b = avg(x, z), avg(small, w)

    def cov(t, v, m):
        return np.einsum("i,ij,ik->jk", v, t - m, t - m, optimize=False)

    S = cov(x, z, a)
    D = cov(small, w, b)
    rel = np.sqrt(np.diag(S))
    gap1 = max(abs(a - b) / rel)
    gap2 = np.max(abs(S - D) / np.outer(rel, rel))
    gap3 = max(abs(avg(transform(x), z) - avg(transform(small), w)))
    cuts = np.r_[0.025, np.arange(0.1, 1.0, 0.1), 0.975]
    g = x[:, 10].argsort()
    threshold = np.r_[0, np.interp(cuts, z[g].cumsum() - 0.5 * z[g], x[g, 10])]
    gap4 = max(abs(avg(x[:, 10, None] <= threshold, z) - avg(small[:, 10, None] <= threshold, w)))
    print("Positive rule:", len(q), "support points. Maximum errors:", gap1, gap2, gap3, gap4)
    assert max(gap1, gap2, gap3, gap4) < 2.0e-8


# Independent log densities at the package integration points


def check_nodes(d):
    # Modules read the chosen mesh and copy design from the environment.
    geom, monthly, decode, trho = s.geom, s.monthly, s.decode, s.trho
    f = pd.read_csv(d / "timing.csv").iloc[0]
    assert int(f.mesh) == int(geom) and f.matched == monthly and f.source == "may"
    x = pd.read_csv(d / "nodes.csv")
    y = x.iloc[:, :12].to_numpy()[:, [2, 3, 4, 5, 6, 7, 8, 9, 11, 10, 0, 1]]
    y[:, trho] *= 0.5
    assert np.isfinite(y).all()
    a = x.copy()
    a["laplace"] = [-g.solve(decode(u))[0] for u in y]
    a["difference"] = a.laplace - a.raw
    a["centered"] = a.difference - np.median(a.difference)
    print(
        d.name,
        len(a),
        "offset",
        np.median(a.difference),
        "max residual",
        max(abs(a.centered)),
        flush=True,
    )
    a.to_csv(d / "ordinates.csv", index_label="index")


# Check reduced rules against the full Sobol average


def at_mode(p, m, eta):
    if s.monthly:
        a = s.agg(s.lik(p, eta)[1])
        y = predict(p, a, m)
        assert len(y) == 2801 and np.isfinite(y).all()
        return y
    # Given the ozone likelihood score at the joint mode, the PM normal
    # equations are linear. The shared spatial score enters January only.
    Q = g.root(g.Zw, p[:2])
    B = g.P @ Q[: g.d, : g.d]
    tau = p[10]
    a, c, _ = g.ar(p[2])
    Y = p[7] ** la.toeplitz(np.arange(4)) / p[6]
    prior = la.block_diag(0.001 * np.eye(9), la.inv(Y))
    A = tau * (B.T @ g.ap)
    D = (tau * B.T) @ (g.wp[:, :, None] * B)
    b = 1.0 / np.sqrt(p[11])
    so = -np.expm1((eta - g.yo) / b) / b
    gy = tau * g.pXy
    gy[9:] += p[8] * (g.Xo[:, :4].T @ so)
    hy = A[:, :, -1].copy()
    W = (p[9] * g.O) @ g.OP @ Q[:, : g.d]
    hy[0] += W.T @ np.bincount(g.jo, so, minlength=len(g.soz))
    x, r, _ = g.cyclic(D, A[:, :, :-1], tau * g.pXX + prior, a, c, hy, gy)
    ep = (x @ B.T)[g.mp, g.jp] + g.Xp @ r
    gp = tau * (g.yp - ep)
    t = s.agg(np.r_[gp, so])
    # Fixed effects for PM and ozone and the four PM annual effects.
    y = predict(p, t, np.r_[r[:9], m[-9:], r[9:]])
    assert len(y) == 2801 and np.isfinite(y).all()
    return y


def check():
    from model import evaluate, initial

    out = []
    check_names = (
        ("journal", "month", "negative", "pre", "alt")
        if s.monthly
        else ("journal", "negative", "near", "positive", "alt")
    )
    for name in check_names:
        if name in (("month",) if s.monthly else ("negative", "near")):
            p = pd.read_csv(s.folder / "results" / name / "fit.csv")[s.names].to_numpy()[0]
        else:
            p = initial(name)
        v, (x, m), eta, _ = g.solve(p)
        u, _, (aa, rr), *_ = evaluate(s.encode(p), details=True)
        pred = at_mode(p, m, eta)
        ref = predict(p, aa, rr)
        e = np.abs(pred - ref)
        print(name, abs(u - v), e.max(), flush=True)
        out.append(
            dict(
                point=name,
                log_density=abs(u - v),
                pm_max=e[: s.np2].max(),
                oz_max=e[s.np2 :].max(),
            )
        )
        assert e.max() < 1e-6 and abs(u - v) < 1e-7
    return pd.DataFrame(out)


def init_predictions():
    global start
    start = [
        np.load(s.folder / "results" / t / "details.npz")["obs"][0 if s.monthly else s.np1 :]
        for t in (("month",) if s.monthly else ("near", "negative"))
    ]


def piece(block):
    p, component, objective, weights = block
    d = np.zeros((weights.shape[1], len(s.kt)))
    maxerr = 0.0
    for h, k, expected, w in zip(p, component, objective, weights):
        try:
            v, (x, m), eta, it = g.solve(h, start[k])
        except (ValueError, np.linalg.LinAlgError):
            v, (x, m), eta, it = g.solve(h)
        maxerr = max(maxerr, abs(v - expected))
        assert maxerr < 1e-6
        d += w[:, None] * at_mode(h, m, eta)
    return d, maxerr


def inputs(root):
    q = pd.concat([pd.read_csv(f) for f in sorted(root.glob("batch*.csv"))], ignore_index=True)
    z = pd.read_csv(root / "indices.csv")
    w = np.exp(q.log_weight.to_numpy() - logsumexp(q.log_weight.to_numpy()))
    v = np.zeros((len(q), 10))
    v[:, 0] = w
    loc = pd.MultiIndex.from_frame(q[["batch", "j"]]).get_indexer(
        pd.MultiIndex.from_frame(z[["batch", "j"]])
    )
    assert min(loc) >= 0 and len(np.unique(loc)) == len(z)
    v[loc, 1] = z.mass
    for j in range(8):
        a = (q.batch != j).values * w
        v[:, 2 + j] = a / a.sum()
    assert np.max(np.abs(v.sum(0) - 1)) < 1e-9
    a = q[s.names].to_numpy()
    b = q.component.values
    c = q.objective.values
    return [
        (a[i : i + 256], b[i : i + 256], c[i : i + 256], v[i : i + 256])
        for i in range(0, len(q), 256)
    ]


def errors(df):
    diff = (df["reduced"] - df["full"]).abs()
    state = {}
    for label, mask in [("pm", df.pm), ("oz", ~df.pm)]:
        t = diff[mask]
        state[label] = dict(
            n=int(mask.sum()),
            median=t.median(),
            maximum=t.max(),
            rmse_shift=np.sqrt((t * t).mean()),
            median_jackknife=df.jackknife[mask].median(),
        )
    return pd.DataFrame(state).T.rename_axis("target").reset_index()


def compare_predictions(dest):
    dest.mkdir(exist_ok=False, parents=True)
    check().to_csv(dest / "dense.csv", index=False)
    tasks = inputs(s.folder / "results" / ("m_confirm" if s.monthly else "confirm"))
    d = np.zeros((10, len(s.kt)))
    with ProcessPoolExecutor(max_workers=6, initializer=init_predictions) as pool:
        diag = []
        for j, (v, err) in enumerate(pool.map(piece, tasks)):
            d += v
            diag.append([j, err])
            if j % 8 == 7:
                print("Blocks checked", j + 1, flush=True)
    pd.DataFrame(diag, columns=["block", "log_density_error"]).to_csv(
        dest / "blocks.csv", index=False
    )
    q = pd.DataFrame(
        dict(
            pm=np.arange(len(s.kt)) < s.np2,
            row=s.test.row.values,
            full=d[0],
            reduced=d[1],
            jackknife=d[2:].std(axis=0) * np.sqrt(7),
        )
    )
    q.to_csv(dest / "modes.csv", index=False)
    np.save(dest / "delete.npy", d[2:])
    tab = errors(q)
    tab.to_csv(dest / "comparison.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["sample", "compress", "check", "predict", "nodes"])
    ap.add_argument("fits", nargs="*")
    args = ap.parse_args()
    args.tag = "m_confirm" if s.monthly else "confirm"
    if args.task == "sample":
        args.workers, args.batches = 6, 8
        args.logn, args.seed = (9, 671566) if s.monthly else (10, 671220)
        sample_batches(args)
    elif args.task == "compress":
        compress(args.tag)
    elif args.task == "check":
        check_rule(s.folder / "results" / args.tag)
    elif args.task == "predict":
        compare_predictions(Path("forecast"))
    else:
        for name in args.fits:
            check_nodes(Path("results") / name)
