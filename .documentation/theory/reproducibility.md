<!-- SPDX-FileCopyrightText: 2026 Jeremy Martinon -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Reproducing the paper

The [paper directory](https://github.com/JMartinon/sl2cfoamxx/tree/main/.paper)
contains the analysis code, measurements and editable diagrams. From the
repository root, use a Python environment with the listed requirements.

```sh
python3 -m pip install -r .paper/requirements.txt
python3 .paper/reproduce.py
```

Open `build/paper/paper.pdf` for the nine figures, twelve tables and phase
calibration. For the numerical analysis alone, add `--data-only`.
The [input inventory](https://github.com/JMartinon/sl2cfoamxx/blob/main/.paper/README.md)
identifies the starting observations and any summaries for each result.
No GPU or library build is required to replay the analysis.

## Accuracy and performance

Triangle supports remove terms that vanish by a selection rule. By contrast,
in a near-zero amplitude nonzero terms can cancel. The ratio of the sum of
their magnitudes to the magnitude of the final result measures sensitivity
to roundoff. Figure 5 compares the relative error in these cases with the
change produced by the next virtual-spin shell. Its cancellation records
belong to an earlier evaluation of the same 664 cases. Table 4 preserves
aggregate reference comparisons.

Figure 6 follows spin at fixed $\Delta\ell$ and varies the number of shells
$\Delta\ell+1$ at fixed spin. The coherent reference builds a full tensor
before projection. Direct contraction projects the boundary data early,
so much less work remains as the channels grow. The workstation timings
describe these specific workloads and hardware. Table 7 isolates contraction
order, and Table 8 compares CPU and two-GPU measurements on the cluster.

## Coherent vertex asymptotics

The large-spin study scales the boundary spins by $\lambda$. The
[semiclassical analysis](https://github.com/JMartinon/sl2cfoamxx/tree/main/.paper/semiclassical)
removes an overall phase, rescales the amplitude by $\lambda^{12}$ and
compares it with successive stationary-phase approximations. The NLO and
NNLO curves include the lower orders. The discrepancy in a window is the
RMS of the residual divided by the RMS of the numerical signal. This
avoids dividing by individual values close to a zero of the oscillation.

The large-$\lambda$ window in Table 9 uses direct observations from
$\lambda=75$ to $80$. Its largest truncation is $\Delta\ell=40$ for the
Lorentzian data at $\gamma=2$ and $20$ for the other three panels.
The corresponding brown curve in Figure 7 uses $\Delta\ell=32$ below
$\lambda=70$. Figure 8 follows the residuals across successive windows
for the Euclidean data.

## Two-vertex self-energy

Glue two vertices along four tetrahedra and fix the remaining boundary
data. For each assignment of the six internal spins, the vertex first
sums virtual-spin shells. Squaring and summing over shared intertwiners
then retains interference between shells. Summing over admissible internal spins with unit face-weight exponent
and suppressing constant boundary-face factors gives

$$
 W(K,\Delta\ell)=
 \sum_{\{j_{ab}\le K\}_{2\le a<b\le5}}
 \left(\prod_{2\le a<b\le5} d_{j_{ab}}\right)
 \sum_{i_2,\ldots,i_5}
 \left|A_{i_1i_2i_3i_4i_5}(\Delta\ell)\right|^2 .
$$

The boundary spins are $1/2$, $i_1=0$, $\gamma=0.1$ and $\rho=\gamma j$.
Here $K$ limits the internal spins. The independent $\Delta\ell$ controls
the virtual-spin expansion of each vertex. Table 10 compares increments
$B_K=W(K)-W(K-1/2)$ at matched $\Delta\ell/K=8/3$. The
[analysis](https://github.com/JMartinon/sl2cfoamxx/tree/main/.paper/self-energy)
also estimates the virtual-spin tail at each $K$ with a Levin transform,
propagating covariance between truncations. It fits the increments of a
power law directly. The effective power $0.981$ with approximate 95%
sampling interval $[0.912,1.050]$ is compatible with linear growth through
$K=48$. This interval holds the extrapolation and power law fixed.
Sensitivity to finite-$K$ corrections is shown in Figure 9.
