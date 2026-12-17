"""Rebuild the paper from saved records or explicitly run new fits."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
from src import results, tables

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
PAPER = ROOT / "paper"
INPUTS = {
    "airdata.csv": "6a3e213e6a810c668a131d5ee889a3117719e00ce50aedbe048eaa408386bc90",
    "Spatiotemporal_modeling.R": "f880d0cdc0cbd5b7f5f942d682aa3863668647b8a87ca5758372c7b0e5f25785",
}
STUDIES = ("gaussian", "station", "extension")


def command(folder, script, *args):
    prefix = ["Rscript", "--vanilla"] if str(script).endswith(".R") else [sys.executable, "-u"]
    subprocess.run([*prefix, script, *args], cwd=folder, check=True)


def inputs(work, path):
    dest = work / "Joint-PM-Ozone"
    dest.mkdir()
    for name, sha in INPUTS.items():
        f = path / name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            raise SystemExit(
                f"Missing or unexpected input {f}. See README.md for the pinned revision."
            )
        shutil.copyfile(f, dest / name)
    return dest


def study_dir(work, name, study):
    job = work / name
    (job / "results").mkdir(parents=True)
    code = job / "code"
    shutil.copytree(SRC / study, code, ignore=shutil.ignore_patterns("__pycache__"))
    if study != "gaussian":
        shutil.copy(SRC / "spd3.py", code)
    if study == "extension":
        for name in ("model.R", "season.c"):
            shutil.copy(SRC / "gaussian" / name, code)
    return job


def refit(work, source, studies):
    out = work / "results"
    out.mkdir()
    if "gaussian" in studies or "extension" in studies:
        (work / "data").mkdir()
        command(work, SRC / "gaussian/study.R", "data", source / "airdata.csv")
    for study in studies:
        print("Running", study, flush=True)
        if study == "station":
            for tag in [*tables.PAIRS, "diagnostic"]:
                job = study_dir(work, tag, study)
                shutil.copytree(ROOT / "meshes", job / "evidence")
                (job / "Joint-PM-Ozone").symlink_to(source, target_is_directory=True)
                first = "original" if tag.split("_")[-1].startswith("a") else "aligned"
                command(job, "code/benchmark.py", tag, first)
            results.station(work, out)
            continue
        job = study_dir(work, study, study)
        shutil.copytree(work / "data", job / "data")
        if study == "gaussian":
            stages = [
                "grid",
                "fixed",
                "precision",
                "intervals",
                "reference",
                "contrasts",
                "networks holdout",
                "networks route",
                "networks route_repeat",
                "joint",
                "halton",
                "accuracy",
            ]
            for stage in stages:
                command(job, "code/study.R", *stage.split())
            results.gaussian(job / "results", out)
        else:
            command(job, "code/extension.R", "basis")
            command(job, "code/benchmark.py")
            command(job, "code/integrate.py")
            results.extension(job / "results", out)


def check():
    results.check_archive(ROOT / "results")
    rows = tables.build(ROOT / "results")
    if rows != (PAPER / "rows.tex").read_text():
        raise SystemExit("Regenerated table rows differ from paper/rows.tex.")
    print("All seven tables match the archived LaTeX rows. Numerical checks passed.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=("check", "paper", "refit"), default="paper")
    parser.add_argument(
        "--input", type=Path, help="Joint-PM-Ozone checkout. Redraws all figures in paper mode."
    )
    parser.add_argument("--study", choices=STUDIES, help="Refit only this study.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O so that numerical checks run.")
    if args.study and args.task != "refit":
        parser.error("--study only applies to refit")
    if args.task == "check" and args.input:
        parser.error("check uses only the saved records")
    if args.task != "refit":
        rows = check()
    if args.task == "check":
        return
    for key in list(os.environ):
        if key.startswith("M3_"):
            del os.environ[key]
    for name in (
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHON3=sys.executable)
    (ROOT / "runs").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=args.task + "-", dir=ROOT / "runs"))
    print("Output directory", work, flush=True)
    if args.task == "refit":
        source = inputs(work, args.input or ROOT / "inputs")
        refit(work, source, [args.study] if args.study else STUDIES)
        if args.study:
            return
        shutil.copy(ROOT / "results/california.csv", work / "results")
        rows = tables.build(work / "results")
    elif args.input:
        inputs(work, args.input)
        shutil.copytree(ROOT / "results", work / "results")
    else:
        shutil.copytree(PAPER / "figures", work / "figures")
    (work / "rows.tex").write_text(rows)
    if not (work / "figures").exists():
        command(work, SRC / "figures.py")
    if args.task == "paper":
        for name in ("main.tex", "references.bib", "arxiv.sty"):
            shutil.copy(PAPER / name, work)
        subprocess.run(
            ["latexmk", "-pdf", "-halt-on-error", "-interaction=nonstopmode", "main.tex"],
            cwd=work,
            check=True,
        )
        print("Paper", work / "main.pdf")


if __name__ == "__main__":
    main()
