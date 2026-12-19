#!/usr/bin/env python3
"""Build the figures and tables from the paper data without the C++ library."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT.parent / "build" / "paper",
                    help="dedicated output directory (default: build/paper)")
    ap.add_argument("--data-only", action="store_true", help="skip PDF compilation")
    args = ap.parse_args()
    out = args.out.resolve()
    if ROOT == out or ROOT in out.parents or out in ROOT.parents:
        ap.error("choose an output directory separate from the inputs")
    if sys.flags.optimize:
        ap.error("run with Python validation enabled (omit -O)")
    if not args.data_only and not shutil.which("latexmk"):
        ap.error("install latexmk and pdfLaTeX or select --data-only")
    out.mkdir(parents=True, exist_ok=True)
    for file in sorted((ROOT / "layout").glob("*.tex")):
        shutil.copyfile(file, out / file.name)
    for part in ("accuracy", "benchmarks", "semiclassical", "self-energy"):
        subprocess.run([sys.executable, "-B", str(ROOT / part / "reproduce.py"), str(out)],
                       check=True)
    for kind, count in [("figure", 9), ("table", 12)]:
        for index in range(1, count + 1):
            if not (out / f"{kind}-{index:02d}.tex").stat().st_size:
                raise ValueError(f"Missing {kind} {index}")
    if not args.data_only:
        with (out / "build.log").open("w", encoding="utf-8") as log:
            status = subprocess.run(["latexmk", "-norc", "-pdf", "-halt-on-error",
                                     "-interaction=nonstopmode", "-file-line-error", "paper.tex"],
                                    cwd=out, stdout=log, stderr=subprocess.STDOUT)
        if status.returncode or not (out / "paper.pdf").is_file():
            sys.exit(f"TeX compilation failed. See {out / 'build.log'}")
        text = (out / "paper.log").read_text(errors="replace")
        if "undefined references" in text or "multiply defined" in text:
            sys.exit(f"Unresolved references. See {out / 'paper.log'}")
    print(f"Reproduced 9 figures, 12 tables and the phase calibration in {out}")


if __name__ == "__main__":
    main()
