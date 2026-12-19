# Reproducing the sl2cfoam++ figures and tables

This directory contains the data, analysis code and TeX layouts for the
paper. The analysis starts from archived measurements. It works offline
after installation, without a compiled vertex library, cluster access or
the manuscript source. It does not rerun the original simulations.

## Build

Use Python 3.11 or newer with NumPy and SciPy. For the PDF install `latexmk`
and pdfLaTeX with Latin Modern, AMS fonts, booktabs, geometry, TikZ and
PGFPlots. From the repository root run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r .paper/requirements.txt
.venv/bin/python .paper/reproduce.py
```

Open `build/paper/paper.pdf`. The same directory contains `figure-01.tex`
through `figure-09.tex`, `table-01.tex` through `table-12.tex` and `phase.tex`.
The standalone layout groups the results by topic. Use the manuscript
for the complete captions, derivations and experimental conditions.

Use `--data-only` to generate all data and TeX without compiling the PDF.
Use `--out DIR` to choose a dedicated output directory. Existing generated
files there can be overwritten. Run without Python's `-O` flag so all
checks remain active. Tested with Python 3.12 and 3.15, NumPy 2.5.5 and SciPy 1.18.1.
The scripts print a summary and exit unsuccessfully
on a failed check. The PDF build log is in `build.log`.

## Inputs by result

| Paper | Included inputs and calculations |
| --- | --- |
| Figures 1–4 and Tables 1–3 | [TikZ and tabular sources](layout) for the networks, leg order, Wigner symbols and symbolic dense costs. These are analytic definitions and counts. |
| Figure 5 | [Cancellation data](accuracy) for 664 evaluations and 16 near-zero cases with their next-shell changes. The script checks the outliers and shell comparisons. |
| Table 4 | [Component summaries](accuracy/stages.csv) give the sample counts and reported maxima. The script formats these summaries. The individual high-precision reference evaluations are unavailable here, so these maxima cannot be independently recomputed from this archive. |
| Figure 6 and Tables 5–6 | [Workstation sweep](benchmarks/workstation.csv) and [stage times](benchmarks/stages.csv) in seconds. Six series, end-point totals and speedups are derived from the recorded timings. |
| Table 7 | [Controlled contractions](benchmarks/orders.csv) include three repeats for each of three methods on 12 inputs. The script compares complex amplitudes, paired ratios, median times, median absolute deviations and median peak memory. |
| Table 8 | [Athene measurements](benchmarks/athene.csv) for 15 matched CPU and dual-A100 points. The script checks the comparison set and calculates the four endpoint ratios from medians. |
| Figures 7–8, Tables 9, 11–12 and Appendix F phase calibration | [Semiclassical analysis](semiclassical/README.md) from complex amplitudes and stationary-phase coefficients. Includes a phase refit, the rescaled curves and normalized RMS discrepancies. |
| Figure 9 and Table 10 | [Self-energy analysis](self-energy/README.md) from 5,248 measured trajectories, screening scores and the sampling design. Includes selection checks, paired sampling covariance, forecasts, extrapolations and power fits. |

## Timing conventions

All workstation sweeps use homogeneous spins, $\gamma=1.2$ and an AMD
Ryzen 9 9950X3D2 Dual Edition with 64 GB RAM and a 32 GB V100. Fixed
intertwiners have $i_a=2j$. Coherent pruning uses $10^{-8}$. Both
backends record elapsed-time medians after tuning. The workstation
reference uses 32 hardware threads. The original records do not identify
its revision or establish identical simplicity maps.

In `workstation.csv` the `cpu_settings` and `gpu_settings` fields give
the recorded host threads, booster threads and spectral tile size in
that order. For full tensors the last two fields are CPU batch and
final tile, or GPU row capacity and producer waves per multiprocessor.
Coherent GPU rows append the pipeline slot count. Zero and `auto` are
the recorded automatic settings. `next_cache` and `next_repeats` are
populated where the reference provided them.

The controlled contraction timings used 32 OpenMP threads on an EPYC 7551
node. The CPU versus GPU measurements used two EPYC 74F3 processors and
two A100 80 GB PCIe GPUs on the same node. CPU timings used 48 threads
for the full tensor and 96 for the coherent amplitude.

## How to interpret the records

- **Accuracy.** Figure 5 is the earlier cancellation experiment in Section 7.
  Its median and maximum are $1.14\times10^{-13}$ and $1.19\times10^{-10}$.
  The separate energy-weighted accuracy check reported in the text gave
  $1.10\times10^{-13}$ and $1.27\times10^{-10}$. Its individual records are
  outside the plotted data.
- **Timing.** In the CSV files `j` is physical spin, `Dl` denotes $\Delta\ell$
  and `sweep` identifies the varying parameter. The workstation data retain
  the plotted grid and the recorded summary times. Empty timing fields mean
  no corresponding measurement. The coherent reference adds full-tensor
  construction and postprocessing. Stage times and end-to-end medians were
  recorded separately. To reproduce Table 6, the script rounds the long
  contraction time to hundredths of an hour and then tenths. It prints a
  warning because 64,257.499 s is 17.8493 h, which rounds directly to 17.8 h.
  Table 5's 17.9 h includes the other stages. All ratios use seconds.
- **Semiclassical curves.** In Figure 7 the brown Lorentzian $\gamma=2$
  series uses $\Delta\ell=32$ below $\lambda=70$ and $\Delta\ell=40$
  thereafter. Table 9 uses the directly measured values for $75\le\lambda\le80$.
- **Self-energy.** The lower-spin census is summarized by stratum. The
  effective exponent interval is conditional on the stated extrapolation
  and fit. It measures sampling uncertainty only.

The scripts generate the plotting data and diagnostics below `data/` in
the output directory. Derived files, compiler products, full vertex
tensors, tuning logs and duplicate simulation outputs are excluded from
the input archive.
