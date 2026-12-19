<!-- SPDX-FileCopyrightText: 2026 Jeremy Martinon -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Theory and conventions

## The Lorentzian EPRL vertex

Consider a four-simplex with boundary tetrahedra labeled $a=1,\ldots,5$. A spin $j_{ab}$ labels each shared triangle, and an intertwiner $i_a$ labels a chosen recoupling basis at tetrahedron $a$. The Lorentzian EPRL vertex is a multilinear function of these five boundary intertwiners. Its foundational construction at finite Barbero–Immirzi parameter $\gamma$ is due to [Engle, Livine, Pereira, and Rovelli, *LQG vertex with finite Immirzi parameter*](https://arxiv.org/abs/0711.0146).

The booster decomposition separates its Lorentzian representation theory into SU(2) recoupling symbols and four-valent booster functions. Gauge fixing at tetrahedron 1 removes one redundant Lorentzian group integration, so four boosters remain. The construction is developed in [Speziale, *Boosting Wigner's nj-symbols*](https://arxiv.org/abs/1609.01632). A graphical derivation of the vertex and its booster decomposition is given by [Donà and Frisoni, *How-To compute EPRL spin foam amplitudes*](https://arxiv.org/abs/2202.04360).

<figure id="vertex-booster-figure" class="theory-figure" markdown="1">

[![Booster decomposition of the EPRL vertex: gauge-fixed intertwiner i1 at the upper left, four surrounding boosters, and six virtual internal spins.](assets/vertex-booster-decomposition.svg)](assets/vertex-booster-decomposition.svg)

<figcaption markdown="1">
**Figure 1. The vertex in the booster decomposition.** The central SU(2)
network contains the boundary intertwiner $i_1$ and the summed intertwiners
$k_2,\ldots,k_5$. The four surrounding booster diagrams connect $k_a$ to
$i_a$ for $a=2,3,4,5$. Gauge-fixed tetrahedron 1, at the upper left, has no booster.
Its links retain $j_{12},j_{13},j_{14},j_{15}$, while the other six links
carry $\ell_{ab}$. The drawing shows connectivity and recoupling pairs. The
ordered conventions are specified in the table below. The TikZ drawing follows
[Donà and Frisoni](https://arxiv.org/abs/2202.04360).
</figcaption>

</figure>

## Simplicity constraints and the two Y-maps

The SL(2,$\mathbb C$) principal-series representation for face $ab$ has labels

$$
(\rho_{ab},k_{ab})=(\gamma(j_{ab}+\eta),j_{ab}),\qquad \eta\in\{0,1\}.
$$

In C++, `LibraryConfig::simplicity_constraint` selects
`SimplicityConstraint::gamma_j` ($\eta=0$, the default) or
`SimplicityConstraint::gamma_j_p1` ($\eta=1$). The semiclassical amplitude
comparison in Section 8 of the paper uses $\eta=1$.

In both cases the Y-map embeds the boundary SU(2) spin $j_{ab}$ into the lowest SU(2) subspace of the selected SL(2,$\mathbb C$) representation. The prescription fixes the Lorentzian labels used throughout the booster computation and therefore the vertex being evaluated. Both prescriptions are supported for fixed, full-tensor, and coherent amplitudes.

The shifted choice is also the convention used in [Gozzini's `sl2cfoam-next` paper](https://arxiv.org/abs/2107.13952), which cites [Alexandrov](https://arxiv.org/abs/1004.2260) and [Ding and Rovelli](https://arxiv.org/abs/0911.0543) in its discussion of weakly imposing the linear simplicity constraints. Alexandrov derives the shifted Lorentzian restriction explicitly. Ding and Rovelli develop the weak-constraint construction in the Euclidean theory. See [the simplicity references](references.md#simplicity-constraints-and-y-map) for their respective roles.

The link label $k_{ab}$ in $(\rho_{ab},k_{ab})$ is an SL(2,$\mathbb C$) representation label. The single-node labels $k_a$ used below are SU(2) intertwiners summed in the booster decomposition. The subscripts distinguish these two conventional uses of $k$.

## Doubled labels and recoupling channels

In this subsection only, capitals denote doubled spins. The [booster recurrence](boosters.md) uses physical spins on all three axes. The public `DSpins` and `DIntertwiners` arrays store the doubled integers $J=2j$ and $I=2i$. The triangle and parity tests use integer arithmetic,

$$
|J_1-J_2|\le J_3\le J_1+J_2,
\qquad J_1+J_2+J_3\equiv0\pmod2.
$$

A four-valent intertwiner coupling $(j_a,j_b)$ and $(j_c,j_d)$ has doubled labels

$$
I=I_{\min},I_{\min}+2,\ldots,I_{\max},
$$

$$
I_{\min}=\max(|J_a-J_b|,|J_c-J_d|),\qquad
I_{\max}=\min(J_a+J_b,J_c+J_d),
$$

provided the two pair sums have equal parity and the interval is nonempty. The axis length is $(I_{\max}-I_{\min})/2+1$ for such an interval.

The five channel pairings are

| Tetrahedron | First pair | Second pair |
| --- | --- | --- |
| 1 | $(j_{12},j_{13})$ | $(j_{14},j_{15})$ |
| 2 | $(j_{23},j_{24})$ | $(j_{25},j_{12})$ |
| 3 | $(j_{34},j_{35})$ | $(j_{13},j_{23})$ |
| 4 | $(j_{45},j_{14})$ | $(j_{24},j_{34})$ |
| 5 | $(j_{15},j_{25})$ | $(j_{35},j_{45})$ |

The full vertex and the coherent coefficients use these compatible bases. A change of pairing generally mixes intertwiner components through a Racah transformation. Spin and normal permutations must therefore be kept together when constructing coherent boundary data.

## Truncating the virtual spins

The six links joining tetrahedra 2 through 5 carry virtual spins.
Each $\ell_{ab}$ starts at $j_{ab}$ and increases in unit steps. The
untruncated vertex sums these spins to infinity. The nonnegative integer
argument `Dl` sets a common truncation $\Delta\ell$ with domain

$$
\mathcal E=\{23,24,25,34,35,45\},\qquad
\mathcal L_{\Delta\ell}=
\prod_{ab\in\mathcal E}\{j_{ab},j_{ab}+1,\ldots,j_{ab}+\Delta\ell\}.
$$

This bounds each increment independently. The six-dimensional box has
$(\Delta\ell+1)^6$ candidate configurations before admissibility restrictions.
The four links incident on the gauge-fixed tetrahedron retain
$\ell_{1a}=j_{1a}$. In memory the doubled labels run from $J_{ab}$ to
$J_{ab}+2\Delta\ell$ in steps of two. At $\Delta\ell=0$ the internal
intertwiner and recoupling sums remain.

## Factorization into a tensor network

Write $d_s=2s+1$. For fixed boundary spins and intertwiner labels, the
truncated vertex is

$$
\begin{aligned}
A_{\boldsymbol i}(\Delta\ell)
&=A_v(\boldsymbol j,\boldsymbol i;\Delta\ell)\\
&=\left(\prod_{a=1}^5\sqrt{d_{i_a}}\right)
\sum_{\boldsymbol\ell\in\mathcal L_{\Delta\ell}}\sum_{\boldsymbol k}
\{15j\}(\boldsymbol j_1,\boldsymbol\ell;i_1,\boldsymbol k)
\prod_{a=2}^5d_{k_a} B_4^\gamma(\boldsymbol j_a,\boldsymbol\ell_a;i_a,k_a).
\end{aligned}
$$

The lists $\boldsymbol j_a$ follow the pairings above. Replace each
spin by its virtual value to obtain $\boldsymbol\ell_a$.
Each $k_a$ in $\boldsymbol k=(k_2,k_3,k_4,k_5)$ labels an admissible SU(2)
intertwiner for $\boldsymbol\ell_a$. Inside a [booster](boosters.md), the
spectral sector $\nu$ labels a separate sum.

Recoupling the first-kind $15j$ symbol introduces one auxiliary spin $x$
and five bare $6j$ tensors $\widehat S_A,\ldots,\widehat S_E$,

$$
\{15j\}=(-1)^\Lambda\sum_x d_x\prod_{\sigma=A}^E\widehat S_\sigma,
\qquad
\Lambda=i_1+\sum_{a=2}^5(k_a+j_{1a})+\sum_{ab\in\mathcal E}\ell_{ab}.
$$

Section 6 distributes the sign among the five tensors. One consistent
grouping of weights is

$$
\begin{aligned}
\prod_{\sigma=A}^E S_\sigma
&=(-1)^\Lambda d_x\sqrt{d_{i_1}}\prod_{\sigma=A}^E\widehat S_\sigma,\\
B_a&=\sqrt{d_{i_a}}\,d_{k_a} B_4^\gamma
=\sqrt{d_{k_a}}\,\widehat B_{i_a k_a},\qquad a=2,\ldots,5.
\end{aligned}
$$

Here $\widehat B_{ik}=\sqrt{d_i d_k}\,B_4^\gamma$ is the stored booster
coefficient. The implementation may move a factor between tensors that
share its index. The product counts each weight once. With boundary spins
suppressed, the contraction becomes

$$
A_{\boldsymbol i}(\Delta\ell)=
\sum_{\boldsymbol\ell\in\mathcal L_{\Delta\ell}}\sum_{\boldsymbol k,x}
S_A S_B S_C S_D S_E\,B_2 B_3 B_4 B_5.
$$

The [contraction chapter](contractions.md#network-and-notation) lists every
index and the five bare symbols. The figure labels the node boosters
$B^{(a)}=B_a$. In particular $B_4$ is the tensor at tetrahedron 4, while
$B_4^\gamma$ denotes the four-valent function at any tetrahedron.

<figure id="vertex-network-figure" class="theory-figure" markdown="1">

[![Full vertex tensor network with five weighted 6j tensors S_A through S_E, four boosters B superscript 2 through 5, and labeled shared indices.](assets/vertex-tensor-network.svg)](assets/vertex-tensor-network.svg)

<figcaption markdown="1">
**Figure 2. The full rank-five tensor network.** Green nodes are the weighted
6j tensors $S_A,\ldots,S_E$. Blue nodes are the boosters
$B^{(2)},\ldots,B^{(5)}$. Filled labeled junctions represent shared indices.
Line crossings without a junction do not connect. The dashed legs carry
the five open boundary intertwiners. In particular, $i_1$ joins $S_A$,
$S_E$, and the output leg, and is not summed in the full tensor. All other
labeled indices are summed over their allowed ranges.
</figcaption>

</figure>

An index shared by more than two tensors forms a hyperedge. Here $x$ occurs in all five $S$ tensors. $\ell_{25}$, $\ell_{24}$, and $\ell_{35}$ each occur in four tensors. The indices $k_2,\ldots,k_5$ and $\ell_{23},\ell_{34},\ell_{45}$ each occur in three. Slicing $x$ and choosing contractions that retain the other shared indices until their final use are central to the computation. The five $i_a$ remain boundary indices of the full tensor.

## Supports and exact structural pruning

A 6j symbol imposes four triangle conditions. The code intersects their intervals and parity restrictions to construct channel lists, allowed ranges and offsets for blocks that may contribute. These describe the support of each tensor. The same supports restrict booster outputs and subsequent contractions.

Supported tensors are locally dense arrays associated with these admissible blocks. They avoid much of the empty space of a single tensor covering the full Cartesian index range. The numerical kernels operate on regular local panels suitable for cache reuse and BLAS.

Triangle pruning removes contributions that are identically zero. It does not discard a nonzero value merely because it is small, nor does it guarantee that every stored value is nonzero. Admissible 6j symbols can vanish through cancellation, and some local rectangular blocks include entries that are not used.

Normalized Wigner recurrences produce complete symbol sequences. The Luscombe–Luban method uses nonlinear ratios near sequence endpoints and three-term recurrence through the interior, with normalization and phase fixing. This supplies reusable sequences without external Wigner tables or an independent special-function call for every tensor entry. The [Wigner chapter](wigner-symbols.md) develops this construction for 6j and 3j symbols, including GPU evaluation of the 6j inputs.

## Fixed, full, and coherent amplitudes

`compute_amplitude` fixes all five $i_a$ and returns a real FP64 scalar.
`compute_full_tensor` leaves all five indices open. Reflection-compatible
data allow compact storage of the logical rank-five tensor. Other inputs
use rectangular storage.

For coherent boundary data, each tetrahedron carries four ordered
spin–normal pairs $(s_t,\boldsymbol n_t)$. Following the outgoing convention
of [Donà, Fanizza, Sarno, and Speziale, Eqs. (9)–(10)](https://arxiv.org/abs/1903.12624),
the coefficient in the orthonormal intertwiner basis is

$$
C(i;\boldsymbol s,\boldsymbol n)=
\sqrt{d_i}\sum_{\boldsymbol m}\iota_i(\boldsymbol s,\boldsymbol m)
\prod_{t=1}^4D^{(s_t)}_{m_t s_t}\bigl(u(\boldsymbol n_t)\bigr).
$$

Here $\iota_i$ is the real four-legged Wigner symbol. The factor
$\sqrt{d_i}$ normalizes the basis. The projected coherent state keeps its
original norm. The section for angles $(\theta,\phi)$ uses the rotation
$e^{-\mathrm i\phi J_z}e^{-\mathrm i\theta J_y}e^{\mathrm i\phi J_z}$,
where $J_y,J_z$ are spin generators. The
[coherent-state chapter](coherent-states.md#the-coefficient-being-evaluated)
expands the symbol into two $3j$ factors and gives the spinor calculation.

Write $C_a(i_a)$ for the resulting coefficient at tetrahedron $a$.
`compute_coherent_amplitude` accepts either the twenty oriented normals
or five coefficient vectors. The complex FP64 amplitude is the multilinear sum

$$
A_{\mathrm{coh}}(\Delta\ell)=
\sum_{i_1,\ldots,i_5}A_{\boldsymbol i}(\Delta\ell)\prod_{a=1}^{5}C_a(i_a).
$$

The contraction uses the coefficients directly without conjugation.
Absorbing $C_2,\ldots,C_5$ into the boosters eliminates four boundary
indices. The remaining $C_1$ meets both $S_A$ and $S_E$, so the two tensors
must use the same $i_1$.

## Approximation and numerical error

The library returns the amplitude at the requested $\Delta\ell$ without
extrapolation. To study the virtual-spin truncation, compare results at
increasing $\Delta\ell$ with fixed boundary data. At each truncation the
adapted Gaussian quadrature, FP64 recurrences and summation introduce
separate numerical errors. The [optional pruning of the first vector](coherent-states.md#optional-truncation-of-the-c1-support)
adds a further approximation. Setting `coherent_amplitude.pruning_ratio`
to zero keeps every nonzero coefficient.

CPU/GPU agreement checks the implementations on shared inputs. Assess
quadrature accuracy and truncation convergence independently.
