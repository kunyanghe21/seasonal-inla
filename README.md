# Fourier transforms and spatial projection for seasonal models in R-INLA

Kunyang He · University of Michigan · MATH 671

[Paper and supplement](paper/report.pdf) · [LaTeX](paper/main.tex) · [Paired timings and validation scores](results/comparisons.csv)

The paper compares calendar and Fourier coordinates for Gaussian fields, then compares mesh and projected fields for joint PM₂.₅ and ozone prediction. In one monthly Model 3 comparison with shared quadrature, total time fell from 16.31 to 5.04 minutes. Separate integration rules changed some posterior standard deviations appreciably. Some simulated networks ran more slowly in Fourier coordinates.

## Rebuild the paper

From the repository root, install the Python dependencies and run the checks. The last command also builds the PDF with pdfLaTeX, BibTeX and latexmk.

```sh
python3 -m pip install -r requirements.txt
python3 run.py check
python3 run.py
```

Both commands use the archived records without fitting any models. The checks compare all eight tables with [the LaTeX rows](paper/rows.tex) and verify selected numerical results from the text. The PDF uses the nine supplied figures. Each build prints the path to a new directory under `runs/`.

| Analysis | Implementation | Numerical checks |
| --- | --- | --- |
| Gaussian models, Tables 1–2 and 6, Figures 1–5 and 8 | [Gaussian fields](src/gaussian) | [Grid search and field estimates](results/gaussian_checks.csv) · [Timings and residuals](results/inla_compare.csv) |
| Model 3, Tables 3–5 and 7, Figures 6–7 | [Station models](src/station) | [Projection and quadrature](results/station_checks.csv) |
| Additional observation errors, Table 8 and Figure 9 | [Extended model](src/extension) | [Integration and field recovery](results/extension_checks.csv) |

In the Model 3 records, `original` denotes the mesh fit and `aligned` the projected fit. The protocols `fixed`, `start` and `full` denote fixed hyperparameters, separate central composite designs and shared quadrature. Speedups divide the baseline median by the alternative median. The published row in Table 5 comes from Table 2 of [Pan et al. (2024)](https://doi.org/10.1016/j.jenvman.2024.121294). The [preprint](https://arxiv.org/abs/2404.14446v1) motivates the additional observation errors.

## Redraw the figures

The station maps and prediction plots use the original observations. Obtain the [public inputs](https://github.com/JN-Pan/Joint-PM-Ozone/tree/86d7b931c56315dd42c2615c5046d01a21125773) once for both plotting and refitting.

```sh
git clone https://github.com/JN-Pan/Joint-PM-Ozone.git inputs
git -C inputs checkout --detach 86d7b931c56315dd42c2615c5046d01a21125773
python3 run.py paper --input inputs
```

The driver checks the SHA-256 hashes of `airdata.csv` and `Spatiotemporal_modeling.R`. The plots use LaTeX when `latex` and `dvipng` are available. The map outline comes from the [U.S. Census Bureau](https://www.census.gov/geographies/mapping-files/2023/geo/carto-boundary-file.html). The [template license](paper/arxiv-LICENSE.txt) applies to [George Kour’s LaTeX style](https://github.com/kourgeorge/arxiv-style).

## Refit the models

The recorded environment used Python 3.9.6, R 4.5.1, Matrix 1.7-3, [INLA](https://www.r-inla.org/download-install) 25.10.19, fmesher 0.8.0 and sp. Use a C compiler with INLA headers and BLAS/LAPACK or Accelerate. The projection checks depend on the INLA version. The full run takes several hours and writes intermediate fit objects to disk.

```sh
python3 run.py refit --input inputs
```

Add `--study gaussian`, `--study station` or `--study extension` to run just one analysis. The station study includes all 15 timed pairs on the supplied reconstructed meshes, plus the separate correction check. Each timed pair uses the same inputs for both representations. Model 3 holds out 2021 outcomes and uses observed covariates.

A single study writes fresh records to its own results directory. A full run also generates `rows.tex` and nine figures. The archived results and paper stay unchanged. Timings depend on hardware and system load. Adaptive integration can select different points on another installation.
