"""Construct the paper's tables from the archived records or a new fit."""

import pandas as pd

FIXED = [
    f"fixed_{mesh}_{monthly}_journal_{rep}"
    for mesh in (779, 780)
    for monthly in (1, 0)
    for rep in ("a1", "b1")
]
CCD = [
    "start_779_1_month_b1",
    "start_779_0_negative_a1",
    "start_779_0_negative_b1",
    "start_780_0_negative_b1",
    "start_779_0_near_b1",
]
SHARED = ["full_779_1_month_a2", "full_779_0_negative_b2"]
PAIRS = FIXED + CCD + SHARED


def row(*values, space=False):
    return " & ".join(map(str, values)) + (" " if space else "") + r"\\"


def scientific(x):
    m, e = f"{x:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def gaussian_costs(records):
    rows = []
    for method, label in [
        ("calendar", "Calendar"),
        ("rotate", "Fourier rotation only"),
        ("split", "Fourier rotation with weight splitting"),
    ]:
        runs = records[records.method == method]
        seconds = runs.groupby("side").elapsed_ms.median() / 1000
        fine = runs[runs.side == 34]
        rows.append(
            row(
                label,
                *(f"{seconds[side]:.3f}" for side in (12, 23, 34)),
                f"{fine.nnz_design.unique().item():,}",
                f"{fine.nnz_H.unique().item():,}",
                scientific(fine.residual.max()),
                scientific(fine.relative_mean.max()),
            )
        )
    return rows


def gaussian(read):
    times, post = [], []

    def timing(d, n, label, output="Field means"):
        sec = d.groupby("method").elapsed_ms.median() / 1000
        a, b = sec.calendar, sec.split
        times.append(
            row(
                label,
                output,
                f"{n:,}",
                (d.method == "calendar").sum(),
                f"{a:.3f}",
                f"{b:.3f}",
                rf"\speed{{{a / b:.2f}}}",
                rf"\ratioPlot{{{(a / b - 1) * 18:.3f}}}",
                space=True,
            )
        )

    fixed = read("inla_compare").query("rep>0")
    precision = read("inla_precision").query("rep>0")
    for runs, label in [(fixed, "None"), (precision, r"$\lambda$")]:
        if times:
            times.append(r"\addlinespace[.4em]")
        for side, d in runs.groupby("side"):
            timing(d, side**2, label)
    timing(read("interval_times").query("rep>0 and mix"), 529, r"$\lambda$", "989 intervals")
    times.append(r"\addlinespace[.4em]")
    fits = read("four_native")
    timing(
        fits.query("par=='precision'").rename(columns={"route": "method"}),
        529,
        r"$\kappa,\tau,\rho,\lambda$",
    )
    nodes = read("four_nodes")
    for par, label in [
        ("range", r"Range $\sqrt{8}/\kappa$"),
        ("amplitude", r"Amplitude $\tau$"),
        ("rho", r"AR coefficient $\rho$"),
        ("precision", r"Precision $\lambda$"),
    ]:
        ref = (nodes[par] * nodes.w).groupby(nodes.batch).sum()
        g = fits[fits.par == par].groupby("route").mean(numeric_only=True)
        post.append(
            row(
                label,
                f"{g.loc['calendar', 'mean']:.5f}",
                f"{g.loc['split', 'mean']:.5f}",
                f"$({g.loc['split', 'lo']:.4f}, {g.loc['split', 'hi']:.4f})$",
                f"{ref.mean():.5f}",
                f"{ref.sem():.5f}",
                space=True,
            )
        )
    return {
        "GaussianTimes": times,
        "GaussianPosterior": post,
        "GaussianCosts": gaussian_costs(fixed),
    }


def station(read):
    fits = read("comparisons").set_index("tag").loc[PAIRS]
    p = read("parameters").query("group=='natural'").copy()
    p["delta"] = (p.aligned_mean - p.original_mean) / p.original_sd
    p["relative"] = 100 * (p.aligned_sd / p.original_sd - 1)
    times, post, diffs = [], [], []
    labels = {"fixed": "Fixed", "start": "Separate CCDs", "full": "Shared quadrature"}

    def field(m):
        return "$w_m(s)$" if m else "$w_1(s)$"

    def init(i):
        return {"negative": "A", "near": "B"}.get(i, "---")

    last = "fixed"
    for (mode, mesh, m, i), d in fits.groupby(
        ["protocol", "mesh", "monthly", "initial"], sort=False
    ):
        if mode != last:
            times.append(r"\midrule")
        last = mode
        a, b = d.original_total.median(), d.aligned_total.median()
        times.append(
            row(
                labels[mode],
                field(m),
                init(i) if mode == "start" else "---",
                mesh,
                len(d),
                f"{a:.1f}",
                f"{b:.1f}",
                rf"\speed{{{a / b:.3f}}}",
                scientific(d.test_mean.max()),
                scientific(d.test_sd.max()),
            )
        )
    params = p[p.tag == CCD[0]].set_index("term")
    terms = [
        (f"{term}_{suffix}", name + " of $" + w + "$")
        for suffix, w in [("pm", "w"), ("o", "v")]
        for term, name in [("range", "Range"), ("sigma", "Amplitude"), ("rho", "AR coefficient")]
    ]
    terms.extend(
        [("tau_pm", r"Gaussian precision $\tau_p$"), ("tau_o", r"Gumbel $\tau_o=1/b^2$")]
    )
    for k, label in terms:
        if k in ("range_o", "tau_pm"):
            post.append(r"\addlinespace[3.5pt]")
        vals = params.loc[k]
        digits = 6 if k.startswith("rho") else 4
        post.append(
            row(
                label,
                *(
                    f"${vals[c]:.{digits}f}$"
                    for c in ("original_mean", "aligned_mean", "original_sd", "aligned_sd")
                ),
                f"${vals.delta:.4f}$",
                f"${vals.relative:.2f}$",
            )
        )
    # Pan et al. report only two decimal places for Model 3.
    scores = [
        row(
            r"\multicolumn{2}{@{}l}{Pan et al. (2024), Model~3}",
            *(x + r"\phantom{000}" for x in ("0.34", "0.78", "0.13", "0.90")),
        ),
        r"\midrule",
    ]
    for tag in (CCD[0], SHARED[0]):
        d = fits.loc[tag]
        if tag == SHARED[0]:
            scores.append(r"\addlinespace[3pt]")
        for method, rep in [("original", "Mesh"), ("aligned", "Projected")]:
            scores.append(
                row(
                    labels[d.protocol] if method == "original" else "",
                    rep,
                    *(
                        f"{d[method + '_' + k]:.5f}"
                        for k in ("pm_rmse", "pm_cor", "oz_rmse", "oz_cor")
                    ),
                )
            )
    for tag in CCD:
        d = fits.loc[tag]
        terms = p[p.tag == tag]
        if len(terms) != 12:
            raise ValueError(f"Incomplete CCD summary for {tag}")
        diffs.append(
            row(
                field(d.monthly),
                init(d.initial),
                d.mesh,
                "Mesh" if d["first"] == "original" else "Projected",
                int(d.original_nodes),
                int(d.aligned_nodes),
                f"{terms.delta.abs().max():.4f}",
                f"{terms.relative.abs().max():.1f}",
                f"{d.endpoint:.4f}",
            )
        )
    return {
        "StationTimes": times,
        "StationPosterior": post,
        "ValidationScores": scores,
        "StationDifferences": diffs,
    }


def extension(read):
    times = []

    def timing(d, col, label, group=""):
        g = d.pivot(index="pair", columns="representation", values=col)
        a, b = g.mesh.median(), g.site.median()
        r = g.mesh / g.site
        times.append(
            row(
                group,
                label,
                len(g),
                f"{a:,.2f}",
                f"{b:,.2f}",
                rf"\speed{{{a / b:.2f}}}",
                f"{r.min():.2f}--{r.max():.2f}",
                space=True,
            )
        )

    d = read("model3_time")
    fixed = d[d.start == "fixed"]
    eb = d[d.start != "fixed"]
    call, total = r"\Rinla{} call", r"\textit{Total}"
    timing(fixed, "inla", call, "Fixed")
    timing(fixed, "wall", total)
    timing(eb, "fit_phase", "Mesh setup and estimation", r"\addlinespace[.4em] External EB")
    timing(eb, "inla", call)
    timing(eb, "wall", total)
    timing(read("field_time"), "wall", "Total with fields")
    timing(read("native13_time"), "wall", total, r"\addlinespace[.4em] \Rinla{} EB")
    return {"ExtensionTimes": times}


def build(folder):
    def read(name):
        return pd.read_csv(folder / (name + ".csv"))

    tables = gaussian(read) | station(read) | extension(read)
    return "".join(
        "\\newcommand{\\" + key + "}{%\n" + "\n".join(body) + "\n}\n"
        for key, body in tables.items()
    )
