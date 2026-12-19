# Semiclassical comparison

Run `python reproduce.py OUTPUT_DIR` from this directory with NumPy and SciPy installed.
The script generates the two PGFPlots figures, Tables 9, 11 and 12, and the phase
table in Appendix F. The parent runner handles TeX compilation. The generated
`data/asymptotics/` directory contains plotted values, `rms.csv` with unrounded
percentages, and `checks.json` with phase, truncation and residual diagnostics.

## Inputs

- `amplitudes.csv` preserves the original complex amplitudes and source line
  numbers from the two numerical runs identified in `parameters.json`.
  The 436 unshifted rows (η = 0) are the largest measured truncation at each λ
  from 2 through 140 for the Euclidean geometry and through 80 for the
  Lorentzian geometry. All 2,442 shifted measurements (η = 1) enter the
  imaginary-component RMS check, including those outside the figure window.
- `parameters.json` records the input file digests, plotting conventions,
  calibrated phases and full-precision stationary-phase coefficients.
  Complex coefficients use [real, imaginary] pairs. The script checks
  the geometric frequencies and phase shifts, refits the shared phase to
  within 2 × 10⁻¹² radians and uses the archived fit for the displayed digits.
  The finite-truncation simulations and saddle derivative contractions are upstream
  calculations. Their outputs are the starting data here.

## Reading the results

Figure 7 uses strict LO and retains the exact face dimensions at NLO and NNLO.
PCHIP joins the measured points, with a dot at every second integer.
**The brown Lorentzian γ = 2 curve uses Δℓ = 32 below λ = 70 and measured
Δℓ = 40 from λ = 70 onward.** The `sourceDlHigh` column records each truncation.
Every RMS uses direct integer measurements at one fixed truncation. In particular,
Table 9 uses the six actual Δℓ = 40 values from λ = 75 through 80 in this panel.

Figure 8 uses disjoint ten-point windows at Δℓ = 20. The reference slopes
are fixed at the last marker. The script verifies the rounded Table 9 values,
the 7% bound on the spread of the rescaled RMS values and the truncation comparisons
reported in Section 8. The Lorentzian change from Δℓ = 36 to 40 is about
19.45 times the RMS of the NNLO correction over λ = 75 through 80.
