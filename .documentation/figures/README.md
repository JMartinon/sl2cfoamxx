<!-- SPDX-FileCopyrightText: 2026 Jeremy Martinon -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Editable theory figures

The [paper layouts](../../.paper/layout) are the single source for the vertex
decomposition, tensor network and both contraction trees (Figures 1–4).
The first figure follows the graphical conventions discussed by
[Donà and Frisoni](https://arxiv.org/abs/2202.04360).

After changing a diagram or its preamble, run `python3 .documentation/render_figures.py`
at the repository root. The renderer needs pdfLaTeX with TikZ, PGFPlots,
the standalone class and `pdf2svg`. It builds in a temporary directory,
disables shell escape and adds accessible titles and descriptions. Each
diagram uses the paper's white background in both themes. Review and commit
the SVGs with the source changes. Ordinary Pages builds require no TeX.
