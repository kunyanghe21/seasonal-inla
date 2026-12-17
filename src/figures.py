"""Common typography, colours and dimensions for the nine paper figures."""

import calendar
import os
from pathlib import Path
from shutil import which

import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.tri import Triangulation


def read(name):
    return pd.read_csv(Path("results") / (name + ".csv"))


def observations():
    return pd.read_csv("Joint-PM-Ozone/airdata.csv")


W = 6.42  # figure width in inches, the text width of the paper
ink = "#000000"
gray = "#666666"
light = "#B3B3B3"
faint = "#EBEBEB"
red = "#D55E00"  # Okabe-Ito vermilion
blue = "#0072B2"  # Okabe-Ito blue
green = "#009E73"  # Okabe-Ito bluish green
dash = (0, (4.5, 2))
dashdot = (0, (5, 1.6, 1.2, 1.6))
dotted = (0, (1.2, 1.6))

# LaTeX preserves the text mappings of Greek letters and minus signs in PDFs.
# Keep the bundled Computer Modern fonts available on Python-only installations.
use_tex = os.getenv("MATH671_USETEX", "1") != "0" and all(
    which(exe) for exe in ("latex", "dvipng")
)
percent = r"\%" if use_tex else "%"

mpl.rcParams.update(
    {
        "font.family": "serif",
        "text.usetex": use_tex,
        "font.serif": ["Computer Modern Roman" if use_tex else "cmr10"],
        "mathtext.fontset": "cm",
        "mathtext.fallback": "cm",
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.linewidth": 0.6,
        "axes.titlepad": 4,
        "axes.labelpad": 3,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "lines.markeredgewidth": 0.8,
        "lines.solid_capstyle": "butt",
        "lines.dash_capstyle": "butt",
        "legend.frameon": False,
        "legend.handlelength": 2.6,
        "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.4,
        "legend.labelspacing": 0.3,
        "legend.columnspacing": 1.4,
        "hatch.linewidth": 0.5,
        "axes.axisbelow": False,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "image.composite_image": False,
        "pdf.compression": 9,
    }
)


def figure(h):
    return plt.figure(figsize=(W, h))


def box(fig, l, b, w, h):
    """Axes from a box in inches measured from the lower left of the figure."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([l / fw, b / fh, w / fw, h / fh])


def heading(a, letter, text=None, **kw):
    a.set_title(f"({letter})" + (f" {text}" if text else ""), **kw)


def handle(c, marker="o", ls="-", opened=False, ms=4):
    return Line2D(
        [],
        [],
        color=c,
        ls=ls,
        lw=1.0 if ls != "none" else 0,
        marker=marker,
        ms=ms,
        mec=c,
        mfc="white" if opened else c,
        mew=0.8,
    )


def noticks(a, which="both"):
    a.tick_params(axis=which, which="both", length=0)


def save(f, name):
    f.canvas.draw()
    b = f.bbox
    for obj in f.findobj(mpl.text.Text):
        if not obj.get_visible() or not obj.get_text():
            continue
        r = obj.get_window_extent(f.canvas.get_renderer())
        if r.x0 < -1 or r.y0 < -1 or r.x1 > b.x1 + 1 or r.y1 > b.y1 + 1:
            print(
                "TEXT EXTENT",
                name,
                obj.get_text(),
                tuple(round(t, 1) for t in (r.x0, r.y0, b.x1 - r.x1, b.y1 - r.y1)),
            )
    f.savefig("figures/" + name + ".pdf", metadata={"CreationDate": None, "Title": name})
    plt.close(f)


# Station locations, counts and map outline

data = observations()
sites = data[["longitude", "latitude"]].drop_duplicates().reset_index(drop=True)
data["site"] = data.groupby(["longitude", "latitude"], sort=False).ngroup() + 1
panel = data[data.year < 2021].groupby(["site", "month"]).pm.count().reset_index(name="n")
geo = read("california")
border = MplPath.make_compound_path(
    *[
        MplPath(x[["lon", "lat"]].to_numpy(), closed=True)
        for _, x in geo.groupby(["part", "ring"])
    ]
)
f = np.cos(37 * np.pi / 180)
extent = (-124.7, -113.9, 32.15, 42.28)
ratio = (extent[3] - extent[2]) / ((extent[1] - extent[0]) * f)  # height/width of a map in print


def base(a, face="none"):
    x0, x1, y0, y1 = extent
    a.set_xlim(x0, x1)
    a.set_ylim(y0, y1)
    a.set_aspect(1 / f)
    a.add_patch(PathPatch(border, facecolor=face, edgecolor="none", zorder=0))
    boundary = PathPatch(border, facecolor="none", edgecolor=ink, lw=0.5, zorder=3)
    a.add_patch(boundary)
    return boundary


def points(a, ids, **kwargs):
    loc = sites.iloc[np.asarray(ids) - 1]
    return a.scatter(loc.longitude, loc.latitude, **kwargs)


def map_grid(a, left=False, bottom=False):
    """Closed frame with graticule ticks; labels only on the outer panels."""
    a.set_xticks([-122, -118], ["122$^\\circ$W", "118$^\\circ$W"] if bottom else [])
    a.set_yticks([34, 37, 40], ["34$^\\circ$N", "37$^\\circ$N", "40$^\\circ$N"] if left else [])
    a.tick_params(labelsize=7, pad=2)


# Training coverage and signed deviations from each reporting station's mode.


def coverage():
    N = panel.pivot(index="site", columns="month", values="n")
    N = N.loc[N.sum(axis=1) > 0]
    b = N.apply(lambda r: r.mode().max(), axis=1)
    d = N.sub(b, axis=0)
    varying = d.ne(0).any(axis=1)
    ix = (
        pd.DataFrame({"mode": b, "sum": N.sum(axis=1)})
        .loc[varying]
        .sort_values(["mode", "sum"])
        .index
    )
    z = d.loc[ix].T.to_numpy()
    assert z.shape == (12, 31) and (z < 0).sum() == 75 and (z > 0).sum() == 21
    fig = figure(2.5)
    a = box(fig, 0.4, 0.5, 1.55, 1.55 * ratio)
    base(a, face="white")
    map_grid(a, True, True)
    heading(a, "a", "Reporting stations")
    points(a, N.index[~varying], s=8, color=gray, edgecolors="white", lw=0.3, zorder=4)
    points(a, ix, s=12, color=ink, marker="D", edgecolors="white", lw=0.35, zorder=5)
    fig.legend(
        [handle(gray, "o", "none", ms=3.6), handle(ink, "D", "none", ms=3.4)],
        ["59 constant", "31 varying"],
        loc="lower left",
        bbox_to_anchor=(0.005, -0.01),
        ncol=2,
        handlelength=0.8,
        columnspacing=1.0,
    )
    a = box(fig, 2.6, 0.55, 3.75, 1.62)
    a.set_ylim(11.5, -0.5)
    a.set_xticks([])
    a.set_yticks(range(12), [calendar.month_abbr[j] for j in range(1, 13)])
    a.tick_params(axis="y", labelsize=7.5, length=0, pad=3)
    for s in a.spines.values():
        s.set_visible(False)
    colors = {-3: "#CB181D", -2: "#FB6A4A", -1: "#FCAE91", 0: "#EFEFEF", 1: "#2171B5"}
    start = 0
    for g in sorted(b.loc[ix].unique()):
        q = z[:, b.loc[ix] == g]
        m = q.shape[1]
        for j in range(12):
            for k in range(m):
                v = q[j, k]
                x = start + k
                a.add_patch(Rectangle((x - 0.46, j - 0.46), 0.92, 0.92, fc=colors[v], lw=0))
                if v < -1:
                    a.plot(
                        x + (np.arange(abs(v)) - (abs(v) - 1) / 2) * 0.24,
                        np.full(abs(v), j),
                        ls="none",
                        marker="o",
                        ms=1.15,
                        mew=0,
                        c="white",
                    )
        a.text(
            start + (m - 1) / 2,
            -1.45,
            "Mode " + str(g) if g == 0 else str(g),
            ha="center",
            va="center",
            fontsize=8,
        )
        a.plot([start - 0.45, start + m - 0.55], [-0.85, -0.85], lw=0.6, c=ink, clip_on=False)
        start += m + 0.6
    a.set_xlim(-0.5, start - 1.1)
    a.set_title("(b) Monthly counts relative to the modal count", pad=17)
    fig.legend(
        [Patch(fc=colors[v], ec="none") for v in [-3, -2, -1, 0, 1]],
        ["$-3$", "$-2$", "$-1$", "0", "+1"],
        loc="lower left",
        bbox_to_anchor=(0.585, 0.005),
        ncol=5,
        handlelength=1.0,
        handleheight=1.0,
        columnspacing=0.9,
        handletextpad=0.35,
        title=None,
    )
    fig.text(0.408, 0.072, "Difference in readings", va="center", fontsize=8)
    save(fig, "counts")


# Hinton diagrams using one weight-to-area mapping and a common row highlight.


def station():
    records = panel
    n = records.loc[records.site == 20].sort_values("month").n.to_numpy()
    assert np.array_equal(n, [4] * 7 + [3] + [4] * 4)
    t = np.arange(12)
    u = np.pi * np.outer(t, np.arange(1, 6)) / 6
    B = np.column_stack(
        (
            np.ones(12) / np.sqrt(12),
            np.cos(u) / np.sqrt(6),
            np.sin(u) / np.sqrt(6),
            (-1.0) ** t / np.sqrt(12),
        )
    )
    B[np.abs(B) < 1e-13] = 0

    def gram(x):
        return np.einsum("ij,ik->jk", x, x)

    np.testing.assert_allclose(gram(B), np.eye(12), atol=1e-13)
    D = np.diag(np.sqrt(n))
    C = np.sqrt(n.min()) * np.eye(12)
    R = np.sqrt(n - n.min())[:, None] * B
    F = D @ B
    np.testing.assert_allclose(gram(F), gram(C) + gram(R), atol=1e-13)
    np.testing.assert_allclose(gram(F), 4 * np.eye(12) - np.outer(B[7], B[7]), atol=1e-13)
    print(
        "Station 20, nonzeros in the four matrices:", [np.count_nonzero(m) for m in [D, F, C, R]]
    )
    return D, F, C, R


def weights():
    fig = figure(1.85)
    labs = [r"$D^{1/2}$", r"$D^{1/2} B$", r"$\sqrt{3}\, I$", r"$(D-3I)^{1/2} B$"]
    for j, (lab, X) in enumerate(zip(labs, station())):
        xc = 0.125 + 0.25 * j
        a = fig.add_axes([xc - 0.118, 0.005, 0.236, 0.84])
        a.set_xlim(-1.13, 12.13)
        a.set_ylim(11.9, -0.9)
        a.set_aspect(1)
        a.axis("off")
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(f"({'abcd'[j]})  {lab}", fontsize=9.5, pad=3)
        for x, h in [(-0.69, 0.35), (11.69, -0.35)]:
            a.plot([x + h, x, x, x + h], [-0.58, -0.58, 11.58, 11.58], lw=0.6, c=ink)
        if j != 2:
            a.add_patch(Rectangle((-0.60, 6.5), 12.2, 1, lw=0, fc=faint, zorder=0))
        for (r, c), v in np.ndenumerate(X):
            if v == 0:
                a.plot(c, r, ".", color=light, ms=1.5, mew=0)
                continue
            s = 0.92 * np.sqrt(abs(v) / 2)
            a.add_patch(
                Rectangle(
                    (c - s / 2, r - s / 2),
                    s,
                    s,
                    fc=ink if v > 0 else "white",
                    ec="none" if v > 0 else ink,
                    lw=0 if v > 0 else 0.55,
                )
            )
    save(fig, "matrices")


# Densities per unit of precision, with unsmoothed quadrature, shared axes and 95% intervals.


def likelihoods():
    d = read("contrasts")
    fig, axs = plt.subplots(2, 1, figsize=(W, 2.72), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.14, top=0.928, hspace=0.36)
    for i, n in enumerate([23, 34]):
        a = axs[i]
        a.set_xlim(4, 17)
        a.set_ylim(-0.5, 3.3)
        a.set_xticks(range(4, 18, 2))
        a.set_yticks(range(4))
        a.axhline(0, c=gray, lw=0.5, zorder=1)
        for j, (model, lab, c, ls) in enumerate(
            [
                ("full", "Full likelihood", ink, "-"),
                ("calendar", "Cell means", red, dash),
                ("split", r"Weights split at $b_i$", blue, dashdot),
            ]
        ):
            s = d[(d.side == n) & (d.model == model)].sort_values("precision")
            x, y = s[["precision", "density"]].to_numpy().T
            mass = np.r_[0, np.cumsum(np.diff(x) * (y[1:] + y[:-1]) / 2)]
            assert abs(mass[-1] - 1) < 0.01 and y.max() < 3.1
            lo, hi = np.interp([0.025, 0.975], mass / mass[-1], x)
            mu = s.post_mean.iloc[0]
            print(n, model, mu, lo, hi)
            support = (x > 4) & (x < 17) & (y > 0.001)
            a.plot(
                x[support],
                y[support],
                c=c,
                lw=1.1,
                ls=ls,
                zorder=3,
                label=f"{lab} (mean {mu:.2f})",
            )
            a.plot([lo, hi], [-0.27] * 2, color=c, lw=1.2, zorder=4, solid_capstyle="butt")
            a.plot([mu], [-0.27], "o", color=c, ms=3.6, mec="white", mew=0.5, zorder=5)
        a.set_ylabel("Density")
        heading(a, "ab"[i], f"{n * n:,} vertices")
        a.legend(loc="upper right")
    axs[1].set_xlabel(r"Observation precision $\lambda$")
    save(fig, "contrasts")


# Empirical log-error histograms. Relative height is normalized within each sample.


def intervals():
    cols = ["mean", "sd", "median", "lo", "hi"]
    errors = read("interval_errors")
    # One decade has the same printed width in both panels.
    spans = [(-13.5, -8.5), (-11.5, -3.0)]
    fig = plt.figure(figsize=(W, 2.3))
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[s[1] - s[0] for s in spans],
        left=0.15,
        right=0.972,
        bottom=0.2,
        top=0.89,
        wspace=0.07,
    )
    for j, (other, label) in enumerate(
        [("calendar", "Fourier vs. calendar"), ("quadrature", "Fourier vs. quadrature")]
    ):
        a = fig.add_subplot(gs[j])
        ticks = np.arange(int(np.ceil(spans[j][0])), int(np.floor(spans[j][1])) + 1)
        a.set_xticks(ticks, [r"$10^{" + str(t) + "}$" for t in ticks])
        a.set_xlim(*spans[j])
        a.set_ylim(-0.3, 5.0)  # after set_xticks, which can widen the limits
        a.set_yticks(
            np.arange(4, -1, -1) + 0.3,
            ["Mean", "SD", "Median", f"2.5{percent} quantile", f"97.5{percent} quantile"]
            if j == 0
            else [],
        )
        noticks(a, "y")
        for h in range(5):
            a.axhline(h, c=light, lw=0.5, zorder=0)
        err = errors.loc[errors.reference == other, cols]
        assert err.shape == (989, 5) and err.min().min() > 0
        for k, col in enumerate(cols):
            z = np.log10(err[col])
            freq, edges = np.histogram(z, bins=np.arange(-13.5, -2.99, 0.1))
            assert freq.sum() == len(err)
            center = np.log10(np.median(err[col]))
            last = z.max()
            y = 4 - k
            # One common bin width. Each series has its own peak normalization.
            h = 0.78 * freq / freq.max()
            idx = np.flatnonzero(freq)
            a.bar(
                edges[idx],
                h[idx],
                width=0.1,
                bottom=y,
                color="#CFCFCF",
                align="edge",
                lw=0,
                zorder=1,
            )
            for group in np.split(idx, np.where(np.diff(idx) != 1)[0] + 1):
                a.stairs(
                    y + h[group],
                    edges[group[0] : group[-1] + 2],
                    baseline=y,
                    lw=0.6,
                    color=ink,
                    zorder=2,
                )
            a.plot([center], [y], "o", color=ink, ms=3.8, mec="white", mew=0.5, zorder=4)
            a.plot([last], [y], "D", color=ink, ms=3.2, mfc="white", mew=0.8, zorder=4)
        heading(a, "ab"[j], label)
    fig.text(
        0.561, 0.06, r"Absolute difference on the log PM$_{2.5}$ scale", ha="center", va="center"
    )
    save(fig, "agreement")


# Network comparisons and the four-parameter reference distribution.


def transfer():
    f = figure(2.64)
    labels = [
        "Complete, 60",
        f"85{percent} reporting, 120",
        f"65{percent} reporting, 180",
        "6-month gap, 120",
        "Complete, 95",
        "3-month gap, 160",
        f"75{percent} reporting, 160",
    ]
    for i, title in enumerate(["Coarse mesh", "Fine mesh"]):
        a = box(f, 1.54 + 2.46 * i, 0.43, 2.30, 1.96)
        a.set(xlim=(0.87, 1.58), ylim=(-0.5, 7.5))
        a.axvspan(0.87, 1, color="#F4F2EF")
        a.axvline(1, color=gray, lw=0.65)
        a.axhline(3.5, color=light, lw=0.65)
        a.set_xticks([0.9, 1, 1.2, 1.4, 1.5], ["0.9", "1.0", "1.2", "1.4", "1.5"])
        a.set_yticks([7, 6, 5, 4, 2, 1, 0], labels if i == 0 else [])
        a.tick_params(axis="y", length=0)
        heading(a, "ab"[i], title)
        a.set_xlabel("Calendar time / Fourier time")
        for stem, top in [("holdout", 7), ("route", 2)]:
            r = (
                read(stem)
                .pivot(index=["side", "case", "seed"], columns="method", values="elapsed_ms")
                .reset_index()
            )
            for case, g in r[r.side == sorted(r.side.unique())[i]].groupby("case"):
                y = top - case + 1
                z = np.sort((g.calendar / g.split).values)
                a.hlines(y, z.min(), z.max(), lw=0.8, color=gray)
                # Three paired observations, with the median drawn exactly once.
                for k, ratio in enumerate(z):
                    a.scatter(
                        ratio,
                        y + 0.19 * (1 - k),
                        s=9.5,
                        marker="D" if k == 1 else "o",
                        edgecolors=ink if k == 1 else (blue if ratio >= 1 else red),
                        facecolors=ink if k == 1 else "white",
                        linewidths=0.65,
                        zorder=3,
                    )
    save(f, "trials")


def shapes():
    q = read("four_nodes")
    f = figure(2.18)
    for i, (x, y, xl, yl, xlim, ylim, xt, yt) in enumerate(
        [
            (
                "range",
                "amplitude",
                "Spatial range",
                r"Amplitude $\tau$",
                (0.14, 0.37),
                (0.43, 1.14),
                [0.16, 0.22, 0.28, 0.34],
                [0.5, 0.7, 0.9, 1.1],
            ),
            (
                "rho",
                "amplitude",
                r"AR coefficient $\rho$",
                r"Amplitude $\tau$",
                (0.83, 0.945),
                (0.43, 1.14),
                [0.84, 0.87, 0.9, 0.93],
                [0.5, 0.7, 0.9, 1.1],
            ),
            (
                "rho",
                "precision",
                r"AR coefficient $\rho$",
                r"Precision $\lambda$",
                (0.83, 0.945),
                (5.25, 6.25),
                [0.84, 0.87, 0.9, 0.93],
                [5.4, 5.7, 6.0, 6.2],
            ),
        ]
    ):
        a = box(f, 0.45 + 2.15 * i, 0.43, 1.61, 1.48)
        X, Y = np.meshgrid(np.linspace(*xlim, 90), np.linspace(*ylim, 90))
        z = gaussian_kde(q[[x, y]].values.T, weights=q.w)(
            np.vstack((X.ravel(), Y.ravel()))
        ).reshape(X.shape)
        u = np.sort(z.ravel())[::-1]
        z0 = u[np.searchsorted(np.cumsum(u) / u.sum(), [0.95, 0.8, 0.5])]
        a.contourf(
            X, Y, z, levels=list(z0) + [z.max() + 1], colors=["#e4f0f5", "#afd3e5", "#589ac2"]
        )
        a.contour(X, Y, z, levels=z0, colors=["#73a8c3", "#3078a3", "#164f76"], linewidths=0.65)
        a.plot(*np.average(q[[x, y]], axis=0, weights=q.w), marker="+", c=ink, ms=6, mew=0.9)
        a.set(xlabel=xl, ylabel=yl, xlim=xlim, ylim=ylim, xticks=xt, yticks=yt)
        C = np.cov(q[[x, y]].values.T, aweights=q.w)
        heading(
            a, "abc"[i], r"$\mathrm{Corr}=" + f"{C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]):.2f}" + r"$"
        )
    save(f, "joint4")


# Components of the median elapsed time in the reported 779-vertex fits.


def timings():
    d = read("comparisons")
    f = figure(2.66)
    colors = ["#DFA762", "#276687"]
    lab = ["Preparation", "Fitting and output"]
    for j in [0, 1]:
        a = box(f, 0.32 + j * 3.19, 0.61, 2.83, 1.69)
        heading(a, "ab"[j], [r"Monthly field $w_m(s)$", r"January field $w_1(s)$"][j])
        a.set(
            xlim=(0, max(37.6, d[["original_total", "aligned_total"]].max().max() / 52)),
            ylim=(-0.59, 4.52),
        )
        a.set_xticks([0, 5, 10, 15, 20, 25, 30, 35])
        a.set_yticks([3.25, 2.49, 0.85, 0.09], ["M", "P", "M", "P"])
        a.tick_params(axis="y", length=0)
        a.set_axisbelow(True)
        a.grid(axis="x", color="#dae1e5", lw=0.43)
        a.axhline(1.72, c="#b5c5cd", lw=0.55)
        for meth, y in [("start", 3.25), ("full", 0.85)]:
            lab0 = "Separate CCDs" if meth == "start" else "Shared quadrature"
            r = d[
                (d.mesh == 779)
                & (d.monthly == 1 - j)
                & (d.protocol == meth)
                & (d.initial != "near")
            ]
            a.text(
                0.56,
                y + 0.65,
                lab0,
                ha="left",
                va="center",
                fontsize=8.5,
                bbox=dict(fc="white", ec="none", pad=0.5),
            )
            for m, side in enumerate(["original", "aligned"]):
                yy = y - 0.76 * m
                total = r[side + "_total"].median() / 60
                prep = r.common_seconds.median() / 60
                pkg = r[side + "_inla"].median() / 60
                other = total - prep - pkg
                assert other >= 0 and len(r) in [1, 2]
                offset = 0.0
                for part, c in zip([prep, pkg + other], colors):
                    a.barh(yy, part, 0.47, left=offset, fc=c, edgecolor="none")
                    offset += part
                a.text(
                    total + 0.48,
                    yy,
                    f"{total:.2f}",
                    va="center",
                    ha="left",
                    fontsize=8.2,
                    bbox=dict(fc="white", ec="none", pad=0.2, alpha=0.9),
                )
    f.legend(
        [Patch(facecolor=c) for c in colors],
        lab,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.012),
        handlelength=1.28,
        frameon=False,
        fontsize=8.7,
    )
    save(f, "stage_cost")


# Observed and predicted log concentrations in 2021.


def predictions():
    d = read("station_fit")
    data = observations().query("year == 2021")
    for tag, column in [("pm_mean.val", "pm"), ("Ozone.val", "ozone")]:
        y = np.log(data[column].dropna().to_numpy())
        d.loc[d.tag == tag, "y"] = y
    assert len(d) == 2801 and d.y.notna().all()
    f = figure(3.426)
    blue1 = "#0B628D"
    orange = "#B74A0C"
    for i, (pm, title, lim, ticks) in enumerate(
        [
            (True, r"Log PM$_{2.5}$", (0.25, 4.36), [1, 2, 3, 4]),
            (False, "Log ozone", (2.53, 4.97), [3, 3.5, 4, 4.5]),
        ]
    ):
        a = box(f, 0.495 + 3.212 * i, 0.426, 2.675, 2.675)
        a.set_aspect("equal", adjustable="box")
        p = d[d.tag.str.startswith("pm") == pm]
        assert p.y.min() >= lim[0] and p.y.max() <= lim[1] and p["mean"].between(*lim).all()
        a.plot(lim, lim, color="#384650", ls=(0, (5, 3)), lw=0.88, zorder=1)
        a.scatter(p.y, p["mean"], s=5.2, color=blue1, alpha=0.25, linewidths=0, zorder=2)
        med = p.groupby(pd.qcut(p.y, 10, duplicates="drop"), observed=True)[
            ["y", "mean"]
        ].median()
        a.plot(
            med.y,
            med["mean"],
            "o-",
            lw=1.10,
            color=orange,
            ms=4.0,
            mec="white",
            mew=0.55,
            zorder=3,
        )
        a.set(
            xlim=lim,
            ylim=lim,
            xticks=ticks,
            yticks=ticks,
            xlabel="Observed log concentration",
            ylabel=r"Posterior mean of $\eta_{pj}$" if pm else r"Posterior mean of $\eta_{oj}$",
        )
        heading(a, "ab"[i], title + r"  ($n=" + str(len(p)) + "$)")
    save(f, "station_fit")


# Plot the two conditional seasonal contrasts and the variance left


def fields():
    mesh = read("field_vertices")
    tri = read("field_triangles").to_numpy() - 1
    grid = Triangulation(mesh.lon, mesh.lat, triangles=tri)
    d = read("field_contrast").to_numpy().T
    share = read("residual_share").to_numpy().T
    f = figure(2.74)
    height = 1.58 * ratio
    bottom = 0.58
    lim = max(0.2, np.ceil(abs(d).max() * 5 - 1.0e-6) * 0.2)
    levels = np.linspace(-lim, lim, 41)
    cmap = LinearSegmentedColormap.from_list(
        "contrast",
        [
            (0.0, "#092F52"),
            (0.19, "#1B628F"),
            (0.32, "#4290B7"),
            (0.42, "#90C8DE"),
            (0.50, "#FCF9F3"),
            (0.58, "#F4BD84"),
            (0.68, "#E78245"),
            (0.81, "#BE4C1F"),
            (1.0, "#802716"),
        ],
    )
    norm = Normalize(-lim, lim)
    for k, name in enumerate(["Shared field", "Ozone-specific field"]):
        a = box(f, 0.40 + k * 1.72, bottom, 1.58, height)
        boundary = base(a, face="#D7D7D7")
        map_grid(a, k == 0, False)
        heading(a, "ab"[k], name)
        layer = a.tricontourf(
            grid, d[k], levels=levels, cmap=cmap, norm=norm, antialiased=False, zorder=1
        )
        layer.set_clip_path(boundary)
        layer.set_edgecolor("face")
        layer.set_linewidth(0.10)
        if d[k].min() < 0 < d[k].max():
            zero = a.tricontour(grid, d[k], levels=[0], linewidths=0.42, colors=[gray], zorder=2)
            zero.set_clip_path(boundary)
    axis = box(f, 0.54, 0.345, 3.02, 0.095)
    b = f.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=axis,
        orientation="horizontal",
        ticks=np.linspace(-lim, lim, 9),
        format="%g",
    )
    b.solids.set_rasterized(False)
    b.solids.set_edgecolor("face")
    b.outline.set_linewidth(0.5)
    b.ax.tick_params(labelsize=7, pad=2, length=2.5, top=True)
    b.set_label("July minus January (log units)", labelpad=1.5, fontsize=8)
    a = box(f, 4.25, bottom, 2.07, height)
    a.set(xlim=(0, 1), ylim=(0, 1))
    ticks = [0, 0.25, 0.5, 0.75, 1]
    a.set_xticks(ticks, ["0", "0.25", "0.5", "0.75", "1"])
    a.set_yticks(ticks, ["0", "0.25", "0.5", "0.75", "1"])
    a.set_xlabel("Residual share of variance")
    a.set_ylabel("Cumulative fraction")
    heading(a, "c", "Residual variance fraction")
    a.axhline(0.5, color=light, lw=0.5, zorder=0)
    for k, c, ls, mk, title in [
        (0, blue, "-", "s", r"Shared $w$"),
        (1, red, dash, "o", r"Ozone-specific $v$"),
    ]:
        x = np.sort(share[k].ravel())
        y = np.arange(1, len(x) + 1) / len(x)
        a.step(np.r_[0, x, 1], np.r_[0, y, 1], lw=1.1, color=c, ls=ls, where="post", label=title)
        a.plot(
            np.median(x), 0.5, ms=4.5, marker=mk, ls="none", mec=c, mfc=c if k == 0 else "white"
        )
    a.legend(loc="lower right", fontsize=8, handlelength=1.75, borderpad=0.1)
    save(f, "fields3")


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    for draw in (
        coverage,
        weights,
        likelihoods,
        intervals,
        shapes,
        timings,
        predictions,
        transfer,
        fields,
    ):
        draw()
