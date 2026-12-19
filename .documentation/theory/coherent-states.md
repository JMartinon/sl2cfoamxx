<!-- SPDX-FileCopyrightText: 2026 Jeremy Martinon -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Coherent boundary states

The coherent amplitude contracts the rank-five vertex tensor with five
complex vectors, one for each boundary tetrahedron. Each vector expresses
a Livine–Speziale coherent intertwiner in the SU(2) basis used by the vertex.
These states were introduced by Livine and Speziale in
[*A new spinfoam vertex for quantum gravity*](https://arxiv.org/abs/0705.0674)
by averaging a tensor product of SU(2) coherent states over the group.
The average projects onto the invariant subspace. The projected state generally has a norm different from one.
The library computes these vectors on the CPU in FP64 from spinors and
Wigner $3j$ recurrences. It then absorbs four of them into the boosters before the large contraction.
This removes four boundary-intertwiner axes from the tensor network.

For the geometric setting and numerical examples, see Donà, Fanizza, Sarno,
and Speziale, [*Numerical study of the Lorentzian EPRL spin foam
amplitude*](https://arxiv.org/abs/1903.12624). The definitions below specify
the phase, pairing, and normalization conventions of this implementation.

## Normals, spinors, and recoupling bases

An oriented face normal is represented by

$$
\vec{n}(\theta,\phi)
=(\sin\theta\cos\phi,\sin\theta\sin\phi,\cos\theta),
\qquad
z(\theta,\phi)=
\begin{pmatrix}
\cos(\theta/2)\\ e^{i\phi}\sin(\theta/2)
\end{pmatrix}.
$$

The normals $\vec{n}_{ab}$ and $\vec{n}_{ba}$ belong to the local frames
of tetrahedra $a$ and $b$. They are separate data. The spinor section above
fixes a phase as well as a direction. Replacing a spinor by
$e^{i\alpha}z$ multiplies its spin-$j$ coherent state by $e^{2ij\alpha}$.
The coefficient construction inserts no antipodal map or complex conjugation
of the supplied spinors.

The public APIs provide the fixed `lorentzian_boundary_angles` and
`euclidean_boundary_angles` reference data in this convention. The Lorentzian
preset closes for face-spin ratios `(5,5,5,5,2,2,2,2,2,2)`, while the Euclidean
preset closes for equal face spins. Both contain twenty ordered pairs in
radians. Selecting a preset supplies boundary normals without changing the
Lorentzian EPRL model evaluated by the library.

The C++ type `BoundaryAngles` lists the twenty normals in ascending
tetrahedron order and then ascending neighbour order, skipping the
tetrahedron itself. For example, its second group is
$(\vec n_{21},\vec n_{23},\vec n_{24},\vec n_{25})$.
The angle-based `compute_coherent_amplitude` call permutes them into
the five local orders below. In each quadruple the intertwiner basis
couples the first two legs and the last two legs.

| Tetrahedron | Ordered spin–normal pairs | Coupling channel |
| --- | --- | --- |
| $1$ | $(j_{12},\vec{n}_{12}),\ (j_{13},\vec{n}_{13}),\ (j_{14},\vec{n}_{14}),\ (j_{15},\vec{n}_{15})$ | $(j_{12},j_{13})\mid(j_{14},j_{15})$ |
| $2$ | $(j_{23},\vec{n}_{23}),\ (j_{24},\vec{n}_{24}),\ (j_{25},\vec{n}_{25}),\ (j_{12},\vec{n}_{21})$ | $(j_{23},j_{24})\mid(j_{25},j_{12})$ |
| $3$ | $(j_{34},\vec{n}_{34}),\ (j_{35},\vec{n}_{35}),\ (j_{13},\vec{n}_{31}),\ (j_{23},\vec{n}_{32})$ | $(j_{34},j_{35})\mid(j_{13},j_{23})$ |
| $4$ | $(j_{45},\vec{n}_{45}),\ (j_{14},\vec{n}_{41}),\ (j_{24},\vec{n}_{42}),\ (j_{34},\vec{n}_{43})$ | $(j_{45},j_{14})\mid(j_{24},j_{34})$ |
| $5$ | $(j_{15},\vec{n}_{51}),\ (j_{25},\vec{n}_{52}),\ (j_{35},\vec{n}_{53}),\ (j_{45},\vec{n}_{54})$ | $(j_{15},j_{25})\mid(j_{35},j_{45})$ |

These are also the bases of the corresponding full-tensor axes and booster
boundary channels. The shared spin–normal mapping constructs each vector
directly in its target basis. A different pairing generally requires a Racah
transformation mixing intertwiner components. For a single tetrahedron,
`compute_coherent_coefficients` takes `TetrahedronDSpins` and `TetrahedronAngles`
already in local order. The spin and angle at each position must refer to
the same leg.

## The coefficient being evaluated

Within one tetrahedron write the physical spins as
$\boldsymbol s=(s_1,s_2,s_3,s_4)$ and let $J_t=2s_t$.
The admissible doubled intertwiner labels $I=2i$ satisfy

$$
\begin{aligned}
I_{\min}&=\max(|J_1-J_2|,|J_3-J_4|),\\
I_{\max}&=\min(J_1+J_2,J_3+J_4),\\
I&=I_{\min},I_{\min}+2,\ldots,I_{\max}.
\end{aligned}
$$

The pair sums $J_1+J_2$ and $J_3+J_4$ must have equal parity and the
interval must be nonempty. The vector has one entry per admissible channel
in increasing order of $i$.

The spin-$s$ coherent state is the highest-weight column of the Wigner matrix,

$$
u(z)=\begin{pmatrix}z_0&-\overline z_1\\z_1&\overline z_0\end{pmatrix},
\qquad
\psi_s(m;z)=D^{(s)}_{ms}(u(z))
=\sqrt{\binom{2s}{s+m}}\,z_0^{s+m}z_1^{s-m}.
$$

The code stores it at index $k=s+m$ from $0$ to $J=2s$.
With $d_i=2i+1$, the real orthonormal basis has components

$$
\begin{aligned}
I_i(\boldsymbol s,\boldsymbol m)
&=\sqrt{d_i}\,\iota_i(\boldsymbol s,\boldsymbol m)\\
&=\sqrt{d_i}\sum_{M=-i}^{i}(-1)^{i+M}
\begin{pmatrix}s_1&s_2&i\\m_1&m_2&-M\end{pmatrix}
\begin{pmatrix}s_3&s_4&i\\m_3&m_4&M\end{pmatrix}.
\end{aligned}
$$

The coherent coefficient is

$$
C(i;\boldsymbol s,\boldsymbol n)=
\sum_{\boldsymbol m}\overline{I_i(\boldsymbol s,\boldsymbol m)}
\prod_{t=1}^{4}\psi_{s_t}(m_t;z_t).
$$

Conjugation acts on the real basis components. The implementation
applies $\sqrt{d_i}$ once, after accumulating the magnetic sums.

## Eliminate one magnetic sum by an SU(2) rotation

For the first spinor $z_1=(a,b)^T$, rotate all four spinors together,

$$
h=u(z_1)^\dagger=\begin{pmatrix}\overline a&\overline b\\-b&a\end{pmatrix},
\qquad z'_t=h z_t,\qquad z'_1=\begin{pmatrix}1\\0\end{pmatrix}.
$$

SU(2) invariance preserves the overlap when the phases of the rotated
spinors are retained. The implementation sets the first spinor exactly to
$(1,0)^T$ to remove roundoff, leaving only $m_1=s_1$. This local rotation
is independent of Lorentzian gauge fixing at tetrahedron 1.

The two $3j$ selection rules fix $m_2=M-s_1$ and $m_4=-M-m_3$.
Writing $\psi_t(m)=\psi_{s_t}(m;z'_t)$ gives two remaining sums,

$$
\begin{aligned}
C(i;\boldsymbol s,\boldsymbol n)
={}&\sqrt{d_i}\sum_M(-1)^{i+M}
\begin{pmatrix}s_1&s_2&i\\s_1&M-s_1&-M\end{pmatrix}
\psi_2(M-s_1)\\
&\times\sum_{m_3}
\begin{pmatrix}s_3&s_4&i\\m_3&-M-m_3&M\end{pmatrix}
\psi_3(m_3)\psi_4(-M-m_3).
\end{aligned}
$$

Both sums run over admissible magnetic numbers.

## Generate magnetic vectors from their peak

Directly evaluating every binomial coefficient and complex power would
repeat work and risk underflow at the endpoints. The implementation chooses
a seed near the peak of the binomial distribution,

$$
k_0=\operatorname{round}(J|z_0|^2),
$$

and evaluates its magnitude using logarithms and log-factorials. Its phase follows from the same powers,

$$
\begin{aligned}
\log|\psi_{k_0}|={}&\tfrac12
\bigl[\log\Gamma(J+1)-\log\Gamma(k_0+1)
-\log\Gamma(J-k_0+1)\bigr]\\
&+k_0\log|z_0|+(J-k_0)\log|z_1|,\\
\arg\psi_{k_0}={}&k_0\arg z_0+(J-k_0)\arg z_1.
\end{aligned}
$$

The remaining components follow from

$$
\begin{aligned}
\psi_{k+1}&=\psi_k
\sqrt{\frac{J-k}{k+1}}\frac{z_0}{z_1},\\
\psi_{k-1}&=\psi_k
\sqrt{\frac{k}{J-k+1}}\frac{z_1}{z_0}.
\end{aligned}
$$

The two pole cases have explicit one-component expressions, including their
spinor phases. The internal default treats a spinor component of magnitude
at most $10^{-14}$ as zero. Spinors are normalized before the rotation and
magnetic-vector generation. For vectors constructed from angles this mainly
protects against roundoff. Each complete magnetic vector has unit squared
norm up to floating-point error.

## Build the real 3j workspace

The $3j$ data depend only on the four spins. At fixed $\mu=2M$, the first
factor supplies a row in $i$, including the sign $(-1)^{i+M}$. For
each $i$ the second factor supplies a row in $m_3$. The
[Wigner recurrences](wigner-symbols.md) use cyclic column permutations
to put each variable in the required position without changing the phase.

The workspace stores the admissible index pairs, the signed first row and
a real matrix of second factors with indices $(i,m_3)$. Multiplication by
the complex vector $\psi_3(m_3)\psi_4(-M-m_3)$ evaluates the inner sum.
The evaluator then multiplies by the signed first factor and $\psi_2(M-s_1)$
and accumulates the blocks. Workspace construction can distribute independent
blocks across CPU threads. Production calls evaluate them serially with the
internal compensated-summation option disabled.

## Projection normalization and closure

Normalizing the spinors does not normalize their projection onto the
invariant subspace. The library retains the coefficients as computed, so

$$
\mathcal N=\sum_i|C(i)|^2
$$

is generally different from one. A convention with normalized coherent
intertwiners would replace each vector by $C(i)/\sqrt{\mathcal N}$ when
$\mathcal N>0$. The corresponding vertex would be divided by
$\prod_{a=1}^{5}\sqrt{\mathcal N_a}$. The implementation applies no such
final rescaling.

The closure vector at tetrahedron $a$ is

$$
\mathbf G_a=\sum_{b\ne a}j_{ab}\vec{n}_{ab}.
$$

It provides a geometric diagnostic of the supplied data. The coefficient
construction remains defined for non-closing data and does not project
normals onto a closed configuration. The `check_closure` function reports
all five vectors in
physical spin units. Enabling `coherent_amplitude.check_closure` requests
a warning on failure for angle-based calls. Computation continues with the
supplied data. This check is disabled by default. Closure alone does not
establish the geometry of a Lorentzian 4-simplex.

The coefficient overload of `compute_coherent_amplitude` accepts five
finite complex vectors, including zero vectors. Supply every channel of
each axis in ascending order. This overload skips the geometric check
and applies the configured $C_1$ threshold.

## Fuse four coefficient vectors into the boosters

In the conventions above, the coherent amplitude is the bilinear contraction

$$
A_{\mathrm{coh}}(\Delta\ell)=
\sum_{i_1,\ldots,i_5} A_{i_1i_2i_3i_4i_5}(\Delta\ell)
\prod_{a=1}^{5}C_a(i_a).
$$

No coefficient is conjugated during booster filling or the final
contraction. For tetrahedra 2 through 5, distribute the sums over $i_a$
into the [weighted boosters](theory.md#factorization-into-a-tensor-network),

$$
\widetilde B_a(k_a,\boldsymbol\ell_a)
=\sum_{i_a}C_a(i_a)B_a(i_a,k_a,\boldsymbol\ell_a),
\qquad a=2,3,4,5.
$$

The real rank-five booster data are generated in bounded slabs. Each slab
is immediately contracted over its boundary-intertwiner axis, producing
complex rank-four data. The slab is then reused. Thus the coherent path
does not first materialize four complete real boosters or the full vertex
tensor. Its outputs retain the exact supports derived from the 6j symbols.

When exact booster permutation symmetries apply, one real slab can feed
several tetrahedra. The producer gathers the union of required intertwiner
labels, aligns each target's own coefficient vector with that union, and
applies the appropriate permutation phases. Distinct coherent vectors are
still contracted separately. Exactly zero coefficients can be omitted
without introducing an approximation.

## The remaining gauge-fixed coefficient

Tetrahedron 1 has no booster. Its coefficient $C_1$ meets the two
$6j$ tensors $S_A$ and $S_E$ (called `sjA` and `sjE` in the source).
The [network](contractions.md) requires the same $i_1$ in both factors.
Projecting them separately would introduce two independent sums.

The CPU route keeps bounded groups of $i_1$ channels, shares the work common
to those channels, and weights their final contributions by $C_1(i_1)$.
The GPU route eliminates $i_1$ earlier. For each fixed $x$, it forms

$$
K_x(k_5,k_2,\ell_{25})=
\sum_{i_1} C_1(i_1)
S_A(x,i_1,k_5,\ell_{25})
S_E(x,i_1,k_2,\ell_{25}).
$$

Since both 6j factors are real, two real strided-batched matrix products
compute the real and imaginary parts of $K_x$. The remaining GPU network
then uses $K_x$ and the four complex fused boosters. Its middle stages use
cuTENSOR, followed by a real matrix product acting on the complex components
and a final kernel restricted to the exact supports. The detailed ordering
and intermediate indices are described in [Contractions](contractions.md).

## Optional truncation of the C1 support

The shared CPU/GPU setting `coherent_amplitude.pruning_ratio` sets
$\tau\in[0,1]$, with default $10^{-8}$. The execution plan discards

$$
\mathcal P_\tau=\{i:|C_1(i)|<\tau\max_j|C_1(j)|\}.
$$

Zero disables relative pruning. Exactly zero entries can still be skipped.
The retained vector keeps its original scale, and $C_2,\ldots,C_5$ remain
unchanged. The CPU saves work on both branches for each discarded channel.
On the GPU the direct saving concerns the construction of $K_x$ and its inputs.

At fixed $\Delta\ell$, let $g_i$ denote the contraction with $i_1=i$
and the other four vectors included. The exact change from pruning is

$$
A_{\mathrm{coh}}^{(0)}-A_{\mathrm{coh}}^{(\tau)}
=\sum_{i\in\mathcal P_\tau}C_1(i)g_i.
$$

Thus $\tau$ bounds the relative size of the omitted coefficients.
The relative error in the amplitude also depends on the $g_i$ and on
cancellation in the full sum.
