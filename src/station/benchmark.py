"""Prepare the common training start or quadrature rule, once per pair."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import softmax


def run(command):
    subprocess.run(command, check=True)
    return time.perf_counter()


def prepare(rule, mesh, mode, label):
    monthly = mode == "month"
    os.environ.update(M3_OUT=f"results/input{mesh}", GEOM=mesh, MONTHLY=str(int(monthly)))
    inputs = Path("validation/results")
    output = Path("summaries") / label
    start = time.perf_counter()
    t1 = run(["Rscript", "--vanilla", "code/station.R", "input"])
    t2 = run(["Rscript", "--vanilla", "code/station.R", "export"])
    search = [sys.executable, "code/model.py"]
    if rule == "ccd":
        initial = "negative" if mode == "negative" else "journal"
        t3 = run([*search, mode, "--label", initial])
        times = {}
    else:
        assert rule == "shared" and mesh == "779"
        tag = "m_confirm" if monthly else "confirm"
        starts = (
            [("month", "journal")] if monthly else [("near", "journal"), ("negative", "negative")]
        )
        commands = [[*search, name, "--label", init, "--hessian"] for name, init in starts]
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, commands))
        t3 = time.perf_counter()
        t4 = run([sys.executable, "code/integrate.py", "sample"])
        t5 = run([sys.executable, "code/integrate.py", "compress"])
        run([sys.executable, "code/integrate.py", "check"])
        shutil.copy(inputs / tag / "design.csv", output)
        times = dict(quadrature_seconds=t4 - t3, compression_seconds=t5 - t4)
    shutil.copy(inputs / mode / "theta.txt", output)
    times.update(
        input_seconds=t1 - start,
        basis_seconds=t2 - t1,
        optimization_seconds=t3 - t2,
        seconds=time.perf_counter() - start,
    )
    (output / "preparation.json").write_text(json.dumps(times, indent=2) + "\n")


def keep(z, q):
    # Version_25.10.19, gmrflib/density.c, GMRFLib_density_prune_weights
    a = z / z.sum()
    order = np.argsort(-a)
    n = np.searchsorted(np.cumsum(a[order]), q) + 1
    if n < len(z):
        assert a[order[n - 1]] > a[order[n]] + 1e-9
    p = a.copy()
    p[order[n:]] = 0
    return p / p.sum()


def verify_weights(key):
    d = Path("results") / key
    design = pd.read_csv(d / "design.csv")
    nodes = pd.read_csv(d / "nodes.csv")
    x = design.iloc[:, :12].to_numpy()
    e, k = cKDTree(x).query(nodes.iloc[:, :12].to_numpy())
    assert len(np.unique(k)) == len(nodes) == len(design) and max(e) < 1.0e-6
    # The executable prints weights relative to the maximum (3 decimals).
    # Configurations returned to R may be grouped by the worker thread.
    hits = []
    path = Path("logs") / (key + ".log")
    if not path.exists():
        path = d / "solver.txt"
    for ln in path.read_text(errors="replace").splitlines():
        m = re.search(r"^config\s+(\d+)\s*/\s*(\d+).*weight=\s*([\d.e+-]+)", ln)
        if m:
            hits.append((int(m[1]), float(m[3])))
        assert "(interupt)" not in ln
    assert [i for i, w in sorted(hits)] == list(range(len(nodes)))
    shown = np.array([w for j, w in sorted(hits)])
    z = design.weight.to_numpy()
    if max(abs(shown - z / z.max())) < 0.00051:
        printed = shown[k]
    else:
        printed = shown
    assert max(abs(printed - z[k] / z.max())) < 0.00051
    pred = keep(z, 0.975)
    coef = keep(z, 0.999)
    print(
        key,
        len(z),
        "node error",
        max(e),
        "weight error",
        max(abs(printed - z[k] / z.max())),
        "predictor terms",
        sum(pred > 0),
        "retained mass",
        z[pred > 0].sum(),
    )
    return pd.DataFrame(
        dict(
            original_index=k,
            error=e,
            weight=z[k],
            printed=printed,
            predictor=pred[k],
            latent=coef[k],
        )
    )


def verify_indices(label):
    d = Path("results") / label
    f = pd.read_csv(d / "timing.csv").iloc[0]
    assert f.source == "may"
    n = int(f.mesh)
    v = {"25.10.19": 17, "23.4.24": 30}[str(f.version)]
    stride = n // v
    anchor = stride // 2 + stride * np.arange(v)
    if f.method == "aligned":
        F = pd.read_csv(d / "anchors.csv")
        assert np.array_equal(F.mesh - 1, anchor)
        n = int(pd.read_csv(d / "projection.csv").r[0])
        anchor = F.projected.to_numpy() - 1
    chunks = 12 * n

    def block(start):
        return np.concatenate([start + i * n + anchor for i in range(12)])

    want = np.r_[
        block(0),
        block(chunks),
        2 * chunks + np.arange(5),
        block(2 * chunks + 5),
        3 * chunks + 5 + np.arange(23),
    ]
    assert len(want) == 36 * v + 28
    seen = []
    counts = []
    bad = 0
    for b in open("logs/" + label + ".log", errors="replace"):
        seen.extend(int(v) for v in re.findall(r"Node\[(\d+)\] delta\[", b))
        counts.extend(int(v) for v in re.findall(r"Number of nodes corrected for \[(\d+)\]", b))
        bad += int(
            bool(
                re.search(
                    "NAN/INF|factorization failed|factorisation failed|failed to converge",
                    b,
                    re.I,
                )
            )
        )
    assert len(seen) > 0
    a, c = np.unique(seen, return_counts=True)
    ok = np.array_equal(a, want)
    if not ok:
        print(
            "different:",
            label,
            "missing",
            np.setdiff1d(want, a)[:8],
            "extra",
            np.setdiff1d(a, want)[:8],
        )
    if f.method != "projected":
        assert ok
    return dict(
        run=label,
        n=n,
        selected=len(a),
        matched=ok,
        min_count=c.min(),
        max_count=c.max(),
        iterations=len(counts),
        nonstandard=sum(j != len(want) for j in counts),
        warning_lines=bad,
    )


ROOT = Path("results")


def time_fit(name, method, threads="6:1"):
    dest = ROOT / name
    env = dict(os.environ, M3_OUT=str(dest), M3_METHOD=method, M3_THREADS=threads)
    with Path("logs", name + ".log").open("w") as log:
        start = time.perf_counter()
        subprocess.run(
            ["Rscript", "--vanilla", "code/station.R", "fit"],
            env=env,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        seconds = time.perf_counter() - start
    (dest / "wall.json").write_text(json.dumps({"seconds": seconds, "returncode": 0}))


def predictions(d):
    file = d / "predictions.csv"
    data = pd.read_csv(file if file.exists() else file.with_suffix(".csv.gz"))
    assert len(data) == 21720
    assert np.isfinite(data[["mean", "sd", "0.025quant", "0.975quant"]]).all().all()
    return data


def identity(d):
    path = d / "input.rds"
    return (
        hashlib.sha256(path.read_bytes()).hexdigest()
        if path.exists()
        else (d / "input.sha256").read_text().strip()
    )


def summarize(tag, first):
    """Charge the common preparation once to each fit, then score the same validation rows."""
    protocol, mesh, monthly, initial, rep = tag.split("_")
    dest = Path("summaries") / tag
    seconds = (
        0
        if protocol == "fixed"
        else json.loads((dest / "preparation.json").read_text())["seconds"]
    )
    row = dict(
        tag=tag,
        protocol=protocol,
        mesh=int(mesh),
        monthly=int(monthly),
        initial=initial,
        rep=rep,
        first=first,
        common_seconds=seconds,
    )
    fits = []
    summaries = []
    params = {}
    for method in ("original", "aligned"):
        name = tag + "_" + method
        d = ROOT / name
        info = pd.read_csv(d / "timing.csv").iloc[0]
        wall = json.loads((d / "wall.json").read_text())
        assert wall["returncode"] == 0 and info.method == method and int(info.mesh) == int(mesh)
        assert int(info.matched) == int(monthly)
        stamp = (identity(d), info.version, info.threads, info["shift"])
        if not fits:
            reference = stamp
        else:
            assert stamp == reference
        for k, value in dict(
            inla=info.inla,
            wall=wall["seconds"],
            total=seconds + wall["seconds"],
            nodes=info.integration,
        ).items():
            row[method + "_" + k] = value
        p = predictions(d)
        test = p[p.tag.str.endswith(".val") & p.y.notna()].reset_index(drop=True)
        for group, short, n in [("pm_mean.val", "pm", 989), ("Ozone.val", "oz", 1812)]:
            q = test[test.tag == group]
            assert len(q) == n
            row[method + "_" + short + "_rmse"] = np.sqrt(((q.y - q["mean"]) ** 2).mean())
            row[method + "_" + short + "_cor"] = q.y.corr(q["mean"])
        fits.append(test)
        if protocol != "fixed":
            if protocol == "start":
                h = pd.read_csv(d / "natural.csv").set_index("term")
                assert len(h) == h.index.nunique() == 12
                params[method] = h[["mean", "sd"]].add_prefix(method + "_")
                weights = softmax(pd.read_csv(d / "nodes.csv").adjusted.to_numpy())
            else:
                weights = pd.read_csv(d / "design.csv").weight.to_numpy()
            weights = np.sort(weights)[::-1]
            assert len(weights) == int(info.integration) and np.isclose(weights.sum(), 1.0)
            summaries.append(
                dict(
                    run=name,
                    saved=len(weights),
                    retained=np.searchsorted(np.cumsum(weights), 0.975) + 1,
                )
            )
    a, b = fits
    assert a[["tag", "row", "y"]].equals(b[["tag", "row", "y"]])
    diff = (
        (
            a[["mean", "sd", "0.025quant", "0.975quant"]]
            - b[["mean", "sd", "0.025quant", "0.975quant"]]
        )
        .abs()
        .max()
    )
    row.update(
        test_mean=diff["mean"],
        test_sd=diff.sd,
        endpoint=max(diff["0.025quant"], diff["0.975quant"]),
    )
    row["ratio_total"] = row["original_total"] / row["aligned_total"]
    if params:
        assert params["original"].index.equals(params["aligned"].index)
        pd.concat(params.values(), axis=1).assign(tag=tag, group="natural").reset_index().to_csv(
            dest / "parameters.csv", index=False
        )
        if int(monthly) and int(mesh) == 779:
            a[["tag", "mean"]].to_csv(dest / "station_fit.csv", index=False)
    if summaries:
        pd.DataFrame(summaries).to_csv(dest / "configuration_counts.csv", index=False)
    pd.DataFrame([row]).to_csv(dest / "comparisons.csv", index=False)
    print(tag, "speedup", row["ratio_total"], "max mean difference", row["test_mean"])


def correction_check():
    # This fixed-parameter diagnostic is excluded from all performance ratios.
    os.environ.update(
        M3_MESH="evidence/mesh780.rds",
        M3_FIXED="1",
        M3_MATCH="0",
        M3_MODE="evidence/journal_theta.rds",
        M3_DIAGNOSTIC="1",
    )
    errors = []
    for method in ("original", "projected", "aligned"):
        time_fit(method, method, "6:1" if method == "original" else "1:1")
        current = predictions(ROOT / method)
        if method == "original":
            reference = current
        else:
            assert reference[["tag", "row"]].equals(current[["tag", "row"]])
            errors.append(
                dict(method=method, maximum=(current["mean"] - reference["mean"]).abs().max())
            )
    pd.DataFrame(errors).to_csv("correction.csv", index=False)


def pair(tag, first):
    protocol, mesh, monthly, mode, rep = tag.split("_")
    dest = Path("summaries") / tag
    dest.mkdir(parents=True)
    os.environ.update(
        M3_MESH=f"evidence/mesh{mesh}.rds",
        M3_MATCH=monthly,
        M3_THREADS="6:1",
        M3_MODE="evidence/journal_theta.rds",
        M3_FIXED=str(int(protocol == "fixed")),
        M3_RESTART=str(int(protocol == "start")),
    )
    if protocol != "fixed":
        prepare("ccd" if protocol == "start" else "shared", mesh, mode, tag)
        os.environ["M3_MODE"] = str(dest / "theta.txt")
        if protocol == "full":
            os.environ["M3_DESIGN"] = str(dest / "design.csv")
    methods = ["original", "aligned"]
    names = [tag + "_" + method for method in methods]
    for method in methods if first == "original" else reversed(methods):
        time_fit(tag + "_" + method, method)
    pd.DataFrame([verify_indices(name) for name in names]).to_csv(dest / "vb.csv", index=False)
    if protocol == "full":
        for name in names:
            verify_weights(name).to_csv(ROOT / name / "executed.csv", index=False)
        run(["Rscript", "--vanilla", "code/station.R", "mixture", tag])
    summarize(tag, first)
    # Appendix checks run outside the timed interval.
    if protocol == "full":
        run([sys.executable, "code/integrate.py", "predict"])
    if protocol == "start":
        run([sys.executable, "code/integrate.py", "nodes", *names])


if __name__ == "__main__":
    Path("logs").mkdir()
    run(["Rscript", "--vanilla", "code/station.R", "meshes"])
    if sys.argv[1] == "diagnostic":
        correction_check()
    else:
        pair(*sys.argv[1:])
