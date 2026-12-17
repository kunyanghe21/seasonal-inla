"""Extract the records used in tables, figures and numerical checks in the text."""

from shutil import copyfile

import numpy as np
import pandas as pd

from .tables import CCD, PAIRS, SHARED


def save_checks(folder, study, values):
    pd.Series(values, name="value").rename_axis("quantity").to_csv(
        folder / (study + "_checks.csv")
    )


def records(folder, out, names):
    for name in names.split():
        copyfile(folder / (name + ".csv"), out / (name + ".csv"))
    return lambda name: pd.read_csv(folder / (name + ".csv"))


def gaussian(folder, out):
    read = records(
        folder,
        out,
        "inla_compare inla_precision interval_times contrasts four_native four_nodes holdout route route_repeat",
    )
    cols = ["mean", "sd", "median", "lo", "hi"]
    idx = ["site", "month"]
    fits = read("intervals").query("rep>0 and mix").set_index(["method", "rep"] + idx)[cols]
    reference = read("interval_reference").query("mix").set_index(idx)[cols]
    err = [
        fits.loc["split"].sub(other).abs().groupby(level=idx).max()
        for other in (fits.loc["calendar"], reference)
    ]
    pd.concat(err, keys=["calendar", "quadrature"], names=["reference"]).reset_index().drop(
        columns=idx
    ).to_csv(out / "interval_errors.csv", index=False)
    times = read("sweeps").groupby("method").ms.median() / 1000
    grid = read("grid").query("method=='joint' and rep==1")
    best = grid.loc[grid.score.idxmax()]
    f = read("four_fields")
    accuracy = read("four_accuracy").set_index("method")
    vals = dict(
        grid_points=len(grid),
        kappa=best.kappa,
        tau=best.tau,
        rho=best.rho,
        sigma=best.sigma,
        cholesky_seconds=times.joint,
        reuse_seconds=times.station,
        relative_field_difference=np.linalg.norm(f.calendar2 - f.split1)
        / np.linalg.norm(f.calendar2),
    )
    for method in ("calendar2", "split1", "reference"):
        for col in ("field_rel", "prediction_rms", "log_rmse"):
            vals[method + "_" + col] = accuracy.loc[method, col]
    save_checks(out, "gaussian", vals)


def station(folder, out):
    for name in ("comparisons", "parameters", "configuration_counts", "station_fit"):
        paths = [folder / tag / "summaries" / tag / (name + ".csv") for tag in PAIRS]
        rows = pd.concat(
            [pd.read_csv(path) for path in paths if path.exists()], ignore_index=True
        )
        rows.to_csv(out / (name + ".csv"), index=False)
    correction = pd.read_csv(folder / "diagnostic/correction.csv").set_index("method").maximum
    vals = dict(unanchored=correction.projected, anchored=correction.aligned)
    offsets = []
    for tag in CCD:
        for fit in ("original", "aligned"):
            df = pd.read_csv(folder / tag / "results" / (tag + "_" + fit) / "ordinates.csv")
            gap = df.laplace - df.raw
            offsets.extend(abs(gap - gap.median()))
    vals.update(ccd_points=len(offsets), max_centered_error=max(offsets))
    for tag, label, run in zip(SHARED, ("monthly", "january"), ("m_confirm", "confirm")):
        root = folder / tag
        rule = root / "validation/results" / run
        full = pd.read_csv(rule / "summary.csv").set_index("which").loc["all"]
        mix = (
            pd.read_csv(root / "summaries" / tag / "agreement.csv")
            .set_index("type")
            .loc["supplied"]
        )
        values = dict(
            points=full.n,
            ess=full.ess,
            reduced=len(pd.read_csv(rule / "design.csv")),
            mean_gap=mix["mean"],
            sd_gap=mix.sd,
            log_density_gap=pd.read_csv(root / "forecast/dense.csv").log_density.abs().max(),
            mode_gap=pd.read_csv(root / "forecast/comparison.csv").maximum.max(),
        )
        vals.update({label + "_" + k: v for k, v in values.items()})
    save_checks(out, "station", vals)


def extension(folder, out):
    read = records(
        folder, out, "model3_time field_time native13_time field_vertices field_triangles"
    )
    times = read("field_time")
    # The first projected field recovery from start A supplies Figure 9.
    j = times.index[(times.start == "A") & (times.representation == "site")][0]
    k = times.iloc[:j].representation.eq("site").sum()
    with np.load(folder / "field_pairs.npz") as f:
        mu, sd = f["fields"][j]
        share = f["missing"][k, :, None, :] / sd**2
    for name, values in [
        ("field_contrast", mu[:, 6] - mu[:, 0]),
        ("residual_share", share.reshape(2, -1)),
    ]:
        pd.DataFrame(values.T, columns=["shared", "ozone"]).to_csv(
            out / (name + ".csv"), index=False
        )
    native = read("native_checks")
    fields = read("field_checks")
    q = (
        read("quadrature_time").groupby("method")[["elapsed", "aggregation"]].sum().sum(axis=1)
        / 60
    )
    with np.load(folder / "quadrature_summary.npz") as f:
        w = f["full_weight"]
        mu = f["full_location"].mean(axis=0)
    values = dict(
        location_gap=native.location.max(),
        half_logdet_gap=native.half_gap.max(),
        field_mean_gap=fields["mean"].max(),
        field_sd_gap=fields.sd.max(),
        endpoint_gap=fields.interval.max(),
        weight_gap=abs(w[:, 0] - w[:, 1]).max(),
        prediction_gap=abs(mu[0] - mu[1]).max(),
    )
    values.update({k + "_minutes": v for k, v in q.items()})
    save_checks(out, "extension", values)


def check_archive(folder):
    """Check reported quantities outside the tables at the precision used in the paper."""

    def read(stem):
        return pd.read_csv(folder / (stem + ".csv"))

    def values(stem):
        return read(stem + "_checks").set_index("quantity").value

    g = values("gaussian")
    assert g.grid_points == 240 and round(g.relative_field_difference, 7) == 0.0000214
    nodes = read("four_nodes")
    weights = nodes.groupby("batch").w
    np.testing.assert_allclose(weights.sum(), np.ones(6))
    ess = 1 / (nodes.w**2).groupby(nodes.batch).sum()
    assert (round(ess.min(), 1), round(ess.max(), 1)) == (449.8, 454.1)
    for name, expected in (("route", (51.62, 55.07)), ("route_repeat", (49.95, 53.29))):
        d = read(name)
        seconds = d.elapsed_ms / 1000
        assert (
            tuple(
                round(seconds[d.method == method].sum(), 2) for method in (d.chosen, "calendar")
            )
            == expected
        )
    s = values("station")
    counts = read("configuration_counts").set_index("run")
    assert len(read("station_fit")) == 2801
    assert (
        counts.loc[counts.index.str.startswith("start_"), "saved"].sum() == s.ccd_points == 1305
    )
    assert round(s.max_centered_error, 3) == 0.019
    for tag, label in zip(SHARED, ("monthly", "january")):
        pair = counts.loc[[tag + "_original", tag + "_aligned"]]
        assert pair.saved.eq(s[label + "_reduced"]).all() and s[label + "_log_density_gap"] < 1e-7
    ext = values("extension")
    assert round(ext.dense_minutes / ext.cycle_minutes, 2) == 3.71
    assert ext.location_gap < 5.14e-5 and ext.endpoint_gap < 7.77e-6
    np.testing.assert_allclose(read("residual_share").median(), [0.303, 0.711], atol=0.0005)
