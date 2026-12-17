"""Independent paired timings for the model with additional observation errors."""

import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results")
bad = r"failed to factor|failed to find|trying to recover|emergency mode|rescue mode|numerical problem|GMRFLib.*error|not positive definite|I will try to fix it"


def read(folder, stem):
    return pd.read_csv(folder / "results" / (stem + ".csv"))


def timed(folder, name, task, *args):
    d = Path(folder) / name
    d.mkdir(parents=True)
    for item in ("code", "data"):
        shutil.copytree(item, d / item)
    (d / "results").mkdir()
    log = d / "run.log"
    print("Starting", d, flush=True)
    with log.open("w") as stream:
        t = time.perf_counter()
        subprocess.run(
            ["Rscript", "--vanilla", "code/extension.R", task, *args],
            cwd=d,
            check=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        wall = time.perf_counter() - t
    text = log.read_text()
    if re.search(bad, text, re.I):
        raise RuntimeError(f"Solver warning in {log}")
    kind = "active_time" if task == "native" else "package_time"
    row = read(d, kind).iloc[0].to_dict()
    row.update(run=name, wall=wall)
    assert wall > 0 and wall >= row["elapsed"] - 0.01
    return d, row


def run_one(pair, label, position, kind, fields=False):
    method = "cycle" if kind or label == "fixed" else "dense"
    rep = "site" if kind else "mesh"
    name = f"{pair:02}-{label}-{rep}"
    d, row = timed(
        "fieldpairs" if fields else "paired",
        name,
        "fields" if fields else "external",
        method,
        label,
        rep,
    )
    assert row["start"] == label and row["representation"] == rep
    assert row["dimension"] == [26220, 11280][kind] and row["qr_error"] < 5e-14
    row.update(pair=pair, order=position, fit_phase=row["mesh"] + row["estimation"])
    if label != "fixed":
        row.update(read(d, "fit").iloc[0].to_dict())
        assert row["success"] and row["gradient"] < 5e-4
    return d, row


def external_pairs():
    times, hyper = [], []
    for pair, (label, first) in enumerate(plan, 1):
        predictions = []
        for order, kind in enumerate([first, 1 - first], 1):
            d, record = run_one(pair, label, order, kind)
            times.append(record)
            hyper.append(read(d, "joint_refit_hyper").assign(run=record["run"]))
            predictions.append(read(d, "native_pred").set_index(["row", "pm"]).location)
        assert predictions[0].index.equals(predictions[1].index)
        assert len(predictions[0]) == 2801
        print("Largest location difference", abs(predictions[0] - predictions[1]).max())
    pd.DataFrame(times).to_csv(R / "model3_time.csv", index=False)
    pd.concat(hyper).to_csv(R / "model3_hyper.csv", index=False)


plan = [
    ("fixed", 0),
    ("A", 1),
    ("B", 0),
    ("fixed", 1),
    ("B", 1),
    ("A", 0),
    ("fixed", 1),
    ("A", 0),
    ("B", 1),
    ("fixed", 0),
    ("B", 0),
    ("A", 1),
]

# Full-field output


def field_pairs():
    plan = [("A", 1), ("B", 0), ("B", 1), ("A", 0)]
    times = []
    arrays = []
    vertices = None
    triangles = None
    for pair, (label, first) in enumerate(plan, 1):
        for pos, kind in enumerate([first, 1 - first], 1):
            d, row = run_one(
                pair,
                label,
                pos,
                kind,
                fields=True,
            )
            row["postprocess"] = read(d, "postprocess").seconds.iloc[0]
            assert row["wall"] > row["elapsed"] + row["postprocess"] - 0.01
            coords = read(d, "vertices")
            if vertices is None:
                vertices = coords
            else:
                pd.testing.assert_frame_equal(vertices, coords)
            tri = read(d, "triangles")
            if triangles is None:
                triangles = tri
            else:
                pd.testing.assert_frame_equal(triangles, tri)
            pred = read(d, "native_pred")
            fields = np.fromfile(d / "results/fields.bin").reshape(2, 2, 12, 785)
            state = dict(
                fields=fields,
                hyper=read(d, "joint_refit_hyper").estimate.values,
                coeff=read(d, "native_coeff")[["mode", "sd"]].values,
                pred=pred.location.values,
                rows=pred.row.values,
                pm=pred.pm.values,
            )
            if kind:
                v = np.load(d / "results/variance.npz")
                state.update(missing=v["missing"], site_sd_gap=v["site_sd_gap"])
            times.append(row)
            arrays.append(state)
        d = np.abs(arrays[-1]["fields"] - arrays[-2]["fields"])
        print("worst mean and SD differences", d.max(axis=(1, 2, 3)), flush=True)
        assert np.isfinite(d).all() and d.max() < 1e-4
    vertices.to_csv(R / "field_vertices.csv", index=False)
    triangles.to_csv(R / "field_triangles.csv", index=False)
    pd.DataFrame(times).to_csv(R / "field_time.csv", index=False)
    keys = set(k for state in arrays for k in state)
    np.savez_compressed(
        R / "field_pairs.npz",
        **{k: np.stack([a[k] for a in arrays if k in a]) for k in sorted(keys)},
    )
    replay(write=True)


def replay(folder=R, write=False):
    t = pd.read_csv(folder / "field_time.csv")
    z = np.load(folder / "field_pairs.npz", allow_pickle=False)
    coords = pd.read_csv(folder / "field_vertices.csv")
    tri = pd.read_csv(folder / "field_triangles.csv")
    assert set(tri.to_numpy().ravel()) == set(range(1, 786))
    assert not tri.duplicated().any() and tri.shape[1] == 3
    assert len(coords) == 785 and np.array_equal(coords.vertex, np.arange(1, 786))
    assert np.isfinite(coords.values).all() and not coords.duplicated(["lon", "lat"]).any()
    assert len(t) == 8 and len(t.groupby(["start", "representation", "order"])) == 8
    assert (t.groupby(["start", "representation", "order"]).size() == 1).all()
    assert t.pair.nunique() == 4 and t.success.all() and t.gradient.max() < 5.0e-4
    assert (t.wall > t.elapsed + t.postprocess - 0.01).all()
    assert z["fields"].shape == (8, 2, 2, 12, 785) and z["pred"].shape == (8, 2801)
    assert z["missing"].shape == (4, 2, 785) and z["site_sd_gap"].shape == (4, 2)
    assert all(np.isfinite(z[k]).all() for k in z.files)
    assert z["fields"][:, 1].min() > 0 and z["site_sd_gap"].max() < 1.0e-4
    assert (z["missing"] >= 0).all() and (z["missing"] > 0).any()
    assert z["coeff"].shape == (8, 23, 2) and z["hyper"].shape == (8, 13)
    data = pd.read_csv("data/model3.csv")
    ix = np.r_[
        data.index[data.year.eq(2021) & data.pm.notna()],
        data.index[data.year.eq(2021) & data.oz.notna()],
    ]
    assert np.all(z["rows"] == ix[None, :] + 1) and np.all(z["pm"] == (np.arange(2801) < 989))
    records = []
    for pair, g in t.groupby("pair"):
        i, j = [g.index[g.representation == k].item() for k in ["mesh", "site"]]
        assert t.start[i] == t.start[j]
        assert t.dimension[i] == 26220 and t.dimension[j] == 11280

        def diff(key):
            return np.abs(z[key][i] - z[key][j])

        k = np.flatnonzero((t.representation == "site").values).tolist().index(j)
        v = z["fields"][j, 1] ** 2
        residual = z["missing"][k, :, None, :]
        assert np.all(v >= residual - 1e-8)
        obj = abs(t.objective[i] - t.objective[j])
        loc = np.max(diff("pred"))
        coef = np.max(diff("coeff"))
        param = np.max(diff("hyper") / np.maximum(1.0, abs(z["hyper"][i])))
        loading = np.max(diff("hyper")[8:10])
        assert obj < 1e-5 and max(loc, coef, loading) < 1e-4 and param < 1e-3
        d = diff("fields")
        assert d.max() < 1e-4
        records.append(
            dict(
                pair=pair,
                start=t.start[i],
                ratio=t.wall[i] / t.wall[j],
                objective=obj,
                location=loc,
                coeff=coef,
                parameter=param,
                loading=loading,
                mean=d[0].max(),
                sd=d[1].max(),
                interval=(d[0] + 1.959963985 * d[1]).max(),
                residual_share=np.median(residual / v),
            )
        )
    checks = pd.DataFrame(records)
    if write:
        checks.to_csv(folder / "field_checks.csv", index=False)
    else:
        pd.testing.assert_frame_equal(
            checks,
            pd.read_csv(folder / "field_checks.csv"),
            check_dtype=False,
            rtol=1.0e-8,
            atol=1.0e-12,
        )
    m = t.groupby("representation")[["wall", "postprocess"]].median()
    print("Both fields, 18,840 marginal means and SDs\n", checks.to_string(index=False))
    print("Medians\n", m, "\nWall ratio", m.wall.mesh / m.wall.site)
    return checks, m


# R-INLA empirical Bayes checks


def assess(state):
    from likelihood import agg, encode, kt, np2, test
    from solvers import cycle_objective as evaluate
    from solvers import predict, scale

    p = state["hyper"]
    u = encode(p)
    f, g, (a, m), Si, dec, eta, score, it = evaluate(u, None, details=True)
    pm = np.arange(len(kt)) < np2
    pred = predict(p, agg(score), m) + np.where(pm, 2.0, 3.9)
    sd = np.sqrt(np.diag(Si))
    vv = np.r_[sd, np.sqrt((p[7] * sd[-1]) ** 2 + (1 - p[7] * p[7]) / p[6])]
    mu = np.r_[m, p[7] * m[-1]]
    assert np.array_equal(test.index.values + 1, state["rows"])
    assert np.array_equal(pm, state["pm"])
    diag = dict(
        objective=f,
        gradient=max(abs(g * scale)),
        decrement=dec,
        location_gap=max(abs(state["location"] - pred)),
        coeff_gap=max(abs(state["coeff"][:, 0] - mu)),
        sd_gap=max(abs(state["coeff"][:, 1] - vv)),
    )
    state.update(ref_loc=pred, ref_coeff=np.column_stack([mu, vv]), grad=g * scale)
    print("CHECK", diag, flush=True)
    return diag


phase = "StDev/Correlation matrix (scaled inverse Hessian)"
eigen = "Eigenvalues of the Hessian"


def extract(t):
    """Archive only the relevant printed lines, with no machine paths."""
    file = R / "native13_diagnostics.txt"
    if Path("active_pairs").is_dir():
        lines = []
        for k in t.run:
            raw = Path("active_pairs", k, "run.log").read_text().splitlines()
            lines.append("Run " + k)
            lines.append([x for x in raw if x.startswith("maxld=")][-1].split(" theta=")[0])
            i = max(i for i, x in enumerate(raw) if x.strip() == eigen)
            j = max(i for i, x in enumerate(raw) if x.strip() == phase)
            lines.extend(raw[i : i + 14])
            lines.extend(raw[j : j + 14])
            lines.extend(x for x in raw if x.startswith("log marginal-likelihood ("))
        file.write_text("\n".join(lines) + "\n")
    return file.read_text()


def parse(raw, run):
    block = raw.split("Run " + run + "\n")[1].split("Run ")[0]
    modal = float(re.search(r"maxld=\s*(\S+)", block)[1])
    gaussian = float(re.search(r"likelihood \(Gaussian\)\s*(\S+)", block)[1])
    integral = float(re.search(r"likelihood \(integration\)\s*(\S+)", block)[1])
    eig = np.array(list(map(float, block.split(eigen)[1].split(phase)[0].split())))
    sds = np.array(
        [float(row.strip().split()[0]) for row in block.split(phase + "\n")[1].splitlines()[:13]]
    )
    assert len(eig) == len(sds) == 13 and np.all(eig > 0.0005) and np.all(sds > 0.0005)
    # The mode is printed to 4 decimals and the eigenvalues to 3.
    half = modal + 6.5 * np.log(2 * np.pi) - gaussian
    assert (
        0.5 * np.log(eig - 0.00051).sum() - 0.00006
        < half
        < 0.5 * np.log(eig + 0.00051).sum() + 0.00006
    )
    return modal, gaussian, integral, half, sds


def native_pairs():
    records = []
    checks = []
    for pair, order in enumerate([("site", "mesh"), ("mesh", "site")], 1):
        estimates = []
        for pos, rep in enumerate(order, 1):
            key = f"{pair}-{rep}"
            d, row = timed("active_pairs", key, "native", rep)
            p = read(d, "native_pred")
            state = dict(
                rows=p.row.values,
                pm=p.pm.values,
                location=p.location.values,
                coeff=read(d, "native_coeff")[["mode", "sd"]].to_numpy(),
                hyper=read(d, "active_hyper").estimate.values,
            )
            row.update(pair=pair, order=pos, threads="4:1", **assess(state))
            assert row["vertices"] == 785 and row["gradient"] < 0.005
            assert np.isnan(row["mode_status"]) or row["mode_status"] == 0
            assert max(row["location_gap"], row["coeff_gap"], row["sd_gap"]) < 1e-4
            estimates.append(state["location"])
            records.append(row)
        checks.append(dict(pair=pair, location=max(abs(estimates[0] - estimates[1]))))
    t = pd.DataFrame(records)
    t.to_csv(R / "native13_time.csv", index=False)
    raw = extract(t)
    t["half"] = [parse(raw, run)[3] for run in t.run]
    for row in checks:
        row["half_gap"] = np.ptp(t.loc[t.pair == row["pair"], "half"].to_numpy())
    pd.DataFrame(checks).to_csv(R / "native_checks.csv", index=False)


if __name__ == "__main__":
    external_pairs()
    field_pairs()
    native_pairs()
