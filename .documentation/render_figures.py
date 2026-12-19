#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Jeremy Martinon
# SPDX-License-Identifier: GPL-3.0-or-later

"""Render the four diagrams from the paper as self-contained SVG assets."""

from pathlib import Path
import shutil
import subprocess
import tempfile
from xml.sax.saxutils import escape


DOCUMENTATION = Path(__file__).resolve().parent
ROOT = DOCUMENTATION.parent
FIGURES = {
    "vertex-booster-decomposition": (
        "Booster decomposition of the Lorentzian EPRL vertex",
        "The gauge-fixed tetrahedron 1 has intertwiner i1 and no booster. "
        "Four booster diagrams join boundary spins j_ab to the lifted spins "
        "ell_ab and internal intertwiners k2 through k5 of the SU(2) network.",
    ),
    "vertex-tensor-network": (
        "Tensor network for the full rank-five Lorentzian EPRL vertex",
        "Five green weighted 6j tensors S_A through S_E and four blue booster "
        "tensors B2 through B5 are connected by labeled index junctions. "
        "The five boundary intertwiners remain open; all other indices are summed. "
        "Crossings without a labeled junction do not connect.",
    ),
    "contraction-cpu": (
        "CPU contraction order",
        "The two outer reductions T1 and T2 feed L and R. Their contraction with the central Wigner tensor finishes each slice.",
    ),
    "contraction-coherent-gpu": (
        "Coherent GPU contraction order",
        "The coherent GPU tree forms X1 through X4 and reduces the remaining virtual spins to obtain each x contribution.",
    ),
}


def diagram_source(number):
    layout = ROOT / ".paper/layout"
    preamble = (layout / "paper.tex").read_text().split(r"\begin{document}")[0]
    preamble = preamble.replace("[10pt]{article}", "[10pt,border=6pt]{standalone}")
    preamble = "\n".join(line for line in preamble.splitlines() if "{geometry}" not in line)
    body = (layout / f"figure-{number:02d}.tex").read_text()
    return f"{preamble}\n\\begin{{document}}\n{body}\n\\end{{document}}\n"


def main():
    for executable in ("pdflatex", "pdf2svg"):
        if not shutil.which(executable):
            raise SystemExit(f"Required figure-rendering tool not found: {executable}")

    assets = DOCUMENTATION / "theory/assets"
    with tempfile.TemporaryDirectory(prefix="sl2cfoam-figures-") as directory:
        build = Path(directory)
        for number, (name, (title, description)) in enumerate(FIGURES.items(), start=1):
            source = build / f"{name}.tex"
            source.write_text(diagram_source(number))
            command = [
                "pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                "-halt-on-error", f"-output-directory={build}", str(source),
            ]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            if result.returncode:
                raise SystemExit(result.stdout + result.stderr)
            if "Missing character:" in result.stdout:
                raise SystemExit(f"Missing glyph in {source.name}:\n{result.stdout}")

            svg = build / f"{name}.svg"
            subprocess.run(["pdf2svg", str(build / f"{name}.pdf"), str(svg)], check=True)
            document = svg.read_text()
            start = document.index("<svg ")
            end = document.index(">", start)
            document = (
                document[:end]
                + ' role="img" aria-labelledby="figure-title figure-description"'
                + document[end:end + 1]
                + '\n<!-- SPDX-FileCopyrightText: 2026 Jeremy Martinon -->'
                + '\n<!-- SPDX-License-Identifier: GPL-3.0-or-later -->'
                + f'\n<title id="figure-title">{escape(title)}</title>'
                + f'\n<desc id="figure-description">{escape(description)}</desc>'
                + '\n<rect width="100%" height="100%" fill="white"/>'
                + document[end + 1:]
            )
            output = assets / f"{name}.svg"
            output.write_text(document)
            print(f"Rendered {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
