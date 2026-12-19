# Two-vertex self-energy

Run `python reproduce.py OUTPUT_DIR` from this directory with NumPy and SciPy.
The script checks Section 9 and generates `table-10.tex` and `figure-09.tex`.
The parent runner compiles the TeX. In `data/self-energy/`, `summary.json`
records the sample counts, truncation comparisons, forecasts and fits.
`estimates.npz` gives the axes `K` and `D`, the estimates `B[K,D]` in units
of 10⁻⁶ and their sampling `covariance[K,D,D']` in units of 10⁻¹².

## Measured data

Here D denotes Δℓ. Both vertices have boundary spins ½, i₁ = 0, γ = 0.1
and ρ = γj. The data combine the October 2026 D = 0 census, November
screening and continuation runs through D = 128, and the December completion
of 95 missing lower-spin evaluations through D = 64. The December run
also continued 6 of 52 and 12 of 223 previously omitted cases through
D = 128. These draws enter once, in the `omitted` groups.

- `contributions.csv.gz` has one row per case reaching D = 64. It gives the
  six doubled internal spins in edge order 23, 24, 25, 34, 35, 45. Each
  `Yd` is the **squared norm of the accumulated vertex** at d, multiplied by
  the six face dimensions and the orbit multiplicity. No sampling weights
  are included. Blank entries beyond the last measurement are unobserved.
  At K = 12, 24 the original unweighted census norm and the residual
  stratum ordinal are retained for the control and draw checks.
- `screen.csv.gz` contains D = 8 ranking scores for six K = 36 and eight
  K = 48 samples of 8,192 labelled configurations. Each column is one sample
  in lexicographic spin order. A blank reuses the identical `Y8` from the
  selected case with that zero-based row index. Separate screen and deep
  runs can differ by roundoff.
- `design.json` records the draws, census control coefficients and residual
  totals. Stratum arrays give population and sample sizes, followed for
  continuation groups by the draw seed. The four group columns in the
  contributions file identify strata for each stage. `sure` denotes certain
  inclusion and an empty label means the case left the sample earlier.

## Reduction and limits

The script counts labelled assignments independently. For K = 12, 24 it
checks the eight symmetries preserving the boundary pairing, the 128
certainty cases per shell and the sampled D = 0 score bands. It replays
the random draws of stratum ordinals. The full census is summarized by
stratum, so the mapping from ordinals to spin tuples is an input. For
K = 36, 48 the script regenerates the uniform samples, ranks the D = 8
scores, replays the draws and averages the resulting cohort estimates.

At D = 64, 76 and 88, two successive four-shell changes predict each
continuation geometrically, with a constant fallback. The script replays
the stratified draws and adds the observed prediction errors with inverse
probability weights. Each earlier covariance term is updated with joint
inclusion probabilities before adding the new conditional variance.

The Levin transform uses five points from D = 112 to 128. The same rule
predicts 40 shells ahead for 44 overlapping tests. The script projects
the paired observations onto the transform gradients before estimating
variances to reduce cancellation. It fits exact half-unit increments by
weighted least squares and repeats the fit with Aitken and Richardson
extrapolations. The 95% profile interval holds the extrapolation and
power law fixed. It covers sampling uncertainty only. Vertex evaluation,
allocation choices and uncertainty in the unmeasured tail are outside
this reproduction.
