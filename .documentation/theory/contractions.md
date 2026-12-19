<!-- SPDX-FileCopyrightText: 2026 Jeremy Martinon -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Contraction algorithms

The [vertex network](theory.md#vertex-network-figure) connects five weighted
SU(2) 6j tensors and four boosters. The order of summation depends on
which boundary indices survive. A single component fixes them all. The full
tensor keeps them open. A coherent scalar sums them against five boundary
vectors.

The library evaluates one slice of the recoupling spin $x$ at a time or
batches several slices. Every 6j tensor depends on $x$, so slicing on this
index limits storage while preserving the reuse of partial contractions.
Within each slice, $\ell_{24}$, $\ell_{25}$ and $\ell_{35}$ each connect
four tensors. Each remaining internal spin or virtual intertwiner connects three. The implementation
either multiplies two tensors while retaining their shared index or fuses
the products and the sum over that index.

| Output and backend | Main contractions | Final accumulation |
| --- | --- | --- |
| Fixed component, CPU | Reuse $P_5,P_2$ and apply supported AXPY and dot kernels | Sum the real scalars $z$ |
| Full tensor, CPU | Fuse the outer sums, form $L,R$ by rank-one updates, then compute $D_R$ by custom loops or DGEMM | Rectangular DGEMM or tiled kernels, with triangular updates for reflection |
| Coherent scalar, CPU | Project the boosters and use complex row kernels for $T_1,T_2,L,R$ | Bilinear complex dots and $C_1$ weighting |
| Full tensor, GPU | Form $W_1,W_2$ during the recurrence, use cuTENSOR for $T_1,T_2$ and FP64 WMMA or SIMT for the panels | Strided-batched DGEMM and optional reflection fold |
| Coherent scalar, GPU | Two real DGEMMs for $K$, a matched product for $X_1$, complex cuTENSOR for $X_2,X_3$ and real DGEMM for $X_4$ | Fused warp kernel and scalar reductions for $W_x$ |

## Network and notation

The spin labels in the equations are physical spins. The implementation
represents spins and intertwiners by doubled integers. Array coordinates
are positions in admissible channel lists. The lifted labels are

$$
\ell_{ab}=j_{ab},j_{ab}+1,\ldots,j_{ab}+\Delta\ell,
\qquad ab\in\{23,24,25,34,35,45\}.
$$

Write $S_A,\ldots,S_E$ for the weighted tensors called `sjA`, …, `sjE` in
the source. The table gives the bare 6j factor for each one.

| Tensor | Bare 6j factor |
| --- | --- |
| $S_A(x,i_1,k_5,\ell_{25})$ | $\left\{\begin{matrix}i_1&\ell_{25}&x\\k_5&j_{14}&j_{15}\end{matrix}\right\}$ |
| $S_B(x,k_5,k_4,\ell_{35},\ell_{45})$ | $\left\{\begin{matrix}k_5&j_{14}&x\\k_4&\ell_{35}&\ell_{45}\end{matrix}\right\}$ |
| $S_C(x,k_3,k_4,\ell_{24},\ell_{34},\ell_{35})$ | $\left\{\begin{matrix}k_4&\ell_{35}&x\\k_3&\ell_{24}&\ell_{34}\end{matrix}\right\}$ |
| $S_D(x,k_3,k_2,\ell_{23},\ell_{24})$ | $\left\{\begin{matrix}k_3&\ell_{24}&x\\k_2&j_{13}&\ell_{23}\end{matrix}\right\}$ |
| $S_E(x,i_1,k_2,\ell_{25})$ | $\left\{\begin{matrix}i_1&\ell_{25}&x\\k_2&j_{13}&j_{12}\end{matrix}\right\}$ |

The stored values also absorb dimension factors and real recoupling phases.
In particular, $S_A$ contains $2x+1$, which must not be inserted a second time
in the contraction. Phase splitting in the generators preserves a real
representation for admissible integer and half-integer labels. Booster
production includes the permutation phases associated with its four node
layouts.

With $B_n$ denoting the booster attached to tetrahedron $n$, the complete
index structure is

$$
\begin{aligned}
A_{i_1i_2i_3i_4i_5}(\Delta\ell)
={}&\sum_{\ell_{23},\ell_{24},\ell_{25},\ell_{34},\ell_{35},\ell_{45}}
\sum_{k_2,k_3,k_4,k_5,x}
S_A(x,i_1,k_5,\ell_{25})\\
&\quad\times S_B(x,k_5,k_4,\ell_{35},\ell_{45})
S_C(x,k_3,k_4,\ell_{24},\ell_{34},\ell_{35})\\
&\quad\times S_D(x,k_3,k_2,\ell_{23},\ell_{24})
S_E(x,i_1,k_2,\ell_{25})\\
&\quad\times B_2(i_2,k_2,\ell_{23},\ell_{24},\ell_{25})
B_3(i_3,k_3,\ell_{34},\ell_{35},\ell_{23})\\
&\quad\times B_4(i_4,k_4,\ell_{45},\ell_{24},\ell_{34})
B_5(i_5,k_5,\ell_{25},\ell_{35},\ell_{45}).
\end{aligned}
$$

Every sum is restricted by its admissibility supports. Tetrahedron 1 is gauge
fixed, so there is no $B_1$.

The notation follows Section 6 of the accompanying paper. A superscript
in square brackets lists the indices held fixed. The product $\odot$
matches shared indices without summing them. The source uses the following
names for the intermediate tensors.

| Symbol | Source names | Meaning |
| --- | --- | --- |
| $P_5,P_2$ | `P5`, `P2` | Matched products for fixed boundary intertwiners |
| $T_1,T_2$ | `T1`, `T2` or `T1_cache`, `T2_cache` | Outer sums over $k_5$ and $k_2$, respectively |
| $L,R$ | `L_panel`, `R_panel` or `L_stack`, `R_stack` | Sums over $\ell_{45}$ and $\ell_{23}$, respectively |
| $\mathsf C^{[\boldsymbol q]}$ | `sjC`, `C_base` | Central block with rows $k_3$ and columns $k_4$ |
| $\mathsf C L,D_R=\mathsf C^T R$ | `CL`, `D_R` or `D_R_stack` | Alternative central products |
| $z,\mathsf Z$ | `z` and the final matrix update | A scalar or matrix contribution for fixed $(x,\boldsymbol q)$ |
| $g_{i_1}$ | `g_i1` | Coherent CPU contribution before weighting by $C_1(i_1)$ |
| $W_1,W_2$ | `cutensor_W1_`, `cutensor_W2_` | Full GPU products shared across an $i_1$ tile |
| $K,X_1,\ldots,X_4,W_x$ | `K_`, `X1` through `X4`, `W_x_tiles` | Coherent GPU chain and tile sums |

## From supported tensors to matrix kernels

Supports describe exact admissibility, including parity. A kernel intersects
the relevant channel ranges before entering its arithmetic loop. Within a
surviving block, the code stores values in contiguous arrays with one
set of bounds for the block. Such a block can still contain zeros from
other constraints or from the numerical value of a symbol. Some GPU operands
are deliberately padded to make their inner loops regular. Support pruning
and dense matrix arithmetic therefore coexist.

The basic row operations are a scaled vector update (AXPY) and a dot product, given by

$$
y_h\leftarrow y_h+\alpha z_h,
\qquad d=\sum_h y_hz_h.
$$

A CPU *microkernel* here is a short loop that applies these operations, or
updates a small output tile, while reusing values in registers. Most CPU
microkernels use restricted pointers and OpenMP SIMD directives. They are
portable C++ loops for which the compiler selects vector instructions.
OpenMP SIMD within a loop is distinct from OpenMP threads processing different
blocks.

For larger matrices, DGEMM denotes the double-precision real BLAS operation

$$
G\leftarrow\alpha\,\operatorname{op}(G_1)\operatorname{op}(G_2)+\beta G.
$$

A transpose flag lets the kernel read the transposed view without copying
the stored array. A leading dimension is the physical pitch between columns in
a column-major view, or rows in a row-major view. It can exceed the number of
rows or columns currently used. Strided batching repeats the same matrix
operation at fixed offsets in the operands. These are the standard
[DGEMM](https://www.netlib.org/lapack/explore-html/dd/d09/group__gemm_ga1e899f8453bcbfde78e91a86a2dab984.html)
and [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) conventions.

The private `CpuBlas.hpp` wrapper dispatches CPU calls to Accelerate on
macOS and to a compatible CBLAS provider such as OpenBLAS, BLIS or MKL on
other platforms. BLAS dimensions use the LP64 interface with FP64 data.
cuBLAS handles the GPU matrix products. cuTENSOR handles contractions with
more general index and stride patterns. Its descriptors identify contracted
indices and indices retained in both operands. The application selects the
contraction graph and layouts, while the vendor library selects its internal
kernel. See the [cuTENSOR user guide](https://docs.nvidia.com/cuda/cutensor/latest/user_guide.html)
for that descriptor model.

## Fixed component on the CPU

### Wing products and reuse

`compute_amplitude` fixes all five external intertwiners. For one $x$ slice,
the two branches start by summing over $k_5$ and $k_2$, respectively.

$$
\begin{aligned}
T_1(k_4,\ell_{35},\ell_{45},\ell_{25})
&=\sum_{k_5}S_B(x,k_5,k_4,\ell_{35},\ell_{45})
S_A(x,i_1,k_5,\ell_{25})
B_5(i_5,k_5,\ell_{25},\ell_{35},\ell_{45}),\\
T_2(k_3,\ell_{23},\ell_{24},\ell_{25})
&=\sum_{k_2}S_D(x,k_3,k_2,\ell_{23},\ell_{24})
S_E(x,i_1,k_2,\ell_{25})
B_2(i_2,k_2,\ell_{23},\ell_{24},\ell_{25}).
\end{aligned}
$$

<figure id="contraction-cpu-figure" class="theory-figure" markdown="1">

[![Two branches reduce k5 and k2 to T1 and T2, form L and R, and meet at the central matrix C.](assets/contraction-cpu.svg)](assets/contraction-cpu.svg)

<figcaption markdown="1">
**Figure 3. From the outer reductions to the central block.**
At fixed $x$, each block $\boldsymbol q$ reuses $T_1$ and $T_2$. It contributes
a scalar $z$ for a fixed component or a matrix $\mathsf Z$ for the
[full tensor](#full-tensor-on-the-cpu) at fixed $i_1$.
</figcaption>

</figure>

At fixed $(\ell_{35},\ell_{45})$, form the scratch panel

$$
P_5(k_5,\ell_{25})=
S_A(x,i_1,k_5,\ell_{25})B_5(i_5,k_5,\ell_{25},\ell_{35},\ell_{45}).
$$

Its $\ell_{25}$ axis is contiguous. The panel is initially zeroed and filled
on the intersection of the $S_A$ and $B_5$ supports. For each $k_4$, a row of
$T_1$ is then a sum of contiguous $P_5$ rows, scaled by the corresponding
$S_B$ value. The implementation performs these sums with supported AXPY
loops. Computing $P_5$ once reuses the multiplication $S_AB_5$ across all
$k_4$ values.

In the notation of the paper, $P_5=S_A\odot B_5$. The other branch reuses
$P_2=S_E\odot B_2$ at fixed $(\ell_{23},\ell_{24})$ across $k_3$. OpenMP can
distribute the independent $(\ell_{35},\ell_{45})$ and
$(\ell_{23},\ell_{24})$ blocks with dynamic scheduling. Each worker owns its
scratch panel and reuses it across blocks.

### Local contraction around the central 6j block

Fixing $\boldsymbol q=(\ell_{24},\ell_{34},\ell_{35})$ selects the real
matrix

$$
\mathsf C^{[\boldsymbol q]}(k_3,k_4)
=S_C(x,k_3,k_4,\ell_{24},\ell_{34},\ell_{35}).
$$

On the left branch,
$\ell_{45}$ now occurs only in $T_1$ and $B_4$. On the right,
$\ell_{23}$ occurs only in $T_2$ and $B_3$. The CPU sums those indices
before applying the central matrix.

$$
\begin{aligned}
L^{[\boldsymbol q]}(k_4,\ell_{25})
&=\sum_{\ell_{45}}
B_4(i_4,k_4,\ell_{45},\ell_{24},\ell_{34})
T_1(k_4,\ell_{35},\ell_{45},\ell_{25}),\\
R^{[\boldsymbol q]}(k_3,\ell_{25})
&=\sum_{\ell_{23}}
B_3(i_3,k_3,\ell_{34},\ell_{35},\ell_{23})
T_2(k_3,\ell_{23},\ell_{24},\ell_{25}).
\end{aligned}
$$

Each row runs along $\ell_{25}$. Its builder intersects booster and
branch supports and accumulates only the allowed intervals. The panels
live for one $\boldsymbol q$ block. Suppressing this fixed label on
$L,R,\mathsf C$, the CPU computes

$$
\begin{aligned}
z^{[x,\boldsymbol q]} &=
\sum_{\ell_{25},k_3,k_4}
R(k_3,\ell_{25})\mathsf C(k_3,k_4)L(k_4,\ell_{25}),\\
A_{\boldsymbol i}^{[x]} &= \sum_{\boldsymbol q} z^{[x,\boldsymbol q]},
\qquad A_{\boldsymbol i} = \sum_x A_{\boldsymbol i}^{[x]}.
\end{aligned}
$$

Write $r_3,r_4$ for the local $k_3,k_4$ support lengths and $N_{25}$ for
the $\ell_{25}$ extent. The code chooses between two ways to form $z$.

| Association | Projected panel | Final operation |
| --- | --- | --- |
| Project onto $k_3$ | $\mathsf C L$, shape $r_3\times N_{25}$ | Sum row dots with $R$ |
| Project onto $k_4$ | $D_R=\mathsf C^T R$, shape $r_4\times N_{25}$ | Sum row dots with $L$ |

The general-spin path forms $\mathsf C L$ when $r_3\leq r_4$ and $D_R$
otherwise. The projected panel needs $\min(r_3,r_4)N_{25}$ values. The
opposite panel can be built a row at a time.

For small reflection-compatible blocks, the CPU can instead store rows
on the smaller side, stream the opposite rows and sum $\ell_{25}$ first.

$$
z^{[x,\boldsymbol q]}=\sum_{k_3,k_4}
\mathsf C(k_3,k_4)\sum_{\ell_{25}}R(k_3,\ell_{25})L(k_4,\ell_{25}).
$$

This avoids constructing a projected panel when there are very few row pairs.
The selector uses the pairwise kernel if $r_3r_4\leq16$, or if
$\min(r_3,r_4)\leq2$, $r_3r_4\leq64$ and $N_{25}\leq8$ together.
These thresholds affect only the order of operations.

### Short-row microkernels and reflection

The adaptive real AXPY and dot helpers explicitly expand active intervals of
length one through four. Longer intervals use a contiguous `omp simd` loop
with a SIMD reduction for dots. The short cases avoid setting up a
general loop for just a few values. The fixed-component contraction uses
these custom kernels throughout.

If the complete boundary and the fixed external intertwiners validate the
reflection described in [Execution and storage](execution.md), the code
visits local-block orbits under
$\ell_{24}\leftrightarrow\ell_{35}$ and $k_3\leftrightarrow k_4$.
A self-reflected block has weight one. A pair of distinct blocks contributes
twice its representative. When both orientations are stored, a support-based
cost estimate can choose the cheaper orientation. It accounts for row construction,
zeroing, projection work, and the lengths of the final intersected rows.
It uses the support bounds of $\mathsf C$ without scanning its entries.

Workers reuse their local scratch and reduce block contributions to the
$x$-slice scalar. The implementation can read resident 6j tensors directly
or generate them in slabs. The public fixed-component production contraction is CPU-only.

## Full tensor on the CPU

### Retaining the boundary axes

`compute_full_tensor` preserves all five intertwiner axes. For a fixed
$i_1$, group the other axes into $\alpha=(i_2,i_3)$ and $\beta=(i_4,i_5)$.
The output slice is $\mathsf A^{[i_1]}(\alpha,\beta)=A_{i_1i_2i_3i_4i_5}$.
If $I_a$ counts the values of $i_a$, its matrix dimensions are
$M=n_\alpha=I_2I_3$ and $N=n_\beta=I_4I_5$. The code uses the flattened
positions $m=\widehat i_2+I_2\widehat i_3$ and
$n=\widehat i_4+I_4\widehat i_5$, where hats denote zero-based positions
in admissible channel lists. In BLAS calls, $\alpha$ and $\beta$ have their
usual separate meaning as the product and accumulation scales.

The wing equations are the same as above, but $T_1$ now retains $i_5$ and
$T_2$ retains $i_2$. Their seed kernel directly computes a three-factor dot
product. For stored support intervals $[b_h,e_h)$ of the three operands,
it sets

$$
h_{\min}=\max(b_1,b_2,b_3),\qquad h_{\max}=\min(e_1,e_2,e_3),
\qquad d=\sum_{k=h_{\min}}^{h_{\max}-1}a_kb_kc_k.
$$

An empty intersection returns zero. The full-tensor kernel fuses all
three factors and the sum with restricted pointers and `omp simd reduction`.
This avoids storing a pair product with an extra $i_5$ or $i_2$ axis.

At fixed $\boldsymbol q$, write $p=\ell_{25}$ and suppress $x$ and $i_1$.
The two panels now carry their respective boundary pairs.

$$
\begin{aligned}
R_p^{[\boldsymbol q]}(k_3,\alpha)
&=\sum_{\ell_{23}}T_2(k_3,\ell_{23},\ell_{24},p,i_2)
B_3(i_3,k_3,\ell_{34},\ell_{35},\ell_{23}),\\
L_p^{[\boldsymbol q]}(k_4,\beta)
&=\sum_{\ell_{45}}B_4(i_4,k_4,\ell_{45},\ell_{24},\ell_{34})
T_1(k_4,\ell_{35},\ell_{45},p,i_5).
\end{aligned}
$$

Custom rank-one updates build these panels. The CPU packs $B_4$ over
$(\ell_{45},i_4)$ once per supported $k_4$ and reuses it over all $p$.
Each $T_1$ scalar updates contiguous $i_4$ values. The other branch reuses
the $B_3$ panel over $(\ell_{23},i_3)$ across $p$. Each $B_3$ scalar
updates a contiguous $i_2$ row from $T_2$. Both inner updates use SIMD
loops. The kernels zero their destinations before the sums and can skip
updates with a zero scale factor.

### Multiplying by the central matrix

With $\boldsymbol q$ implicit on the right, the CPU first applies
$\mathsf C^T$ to $R_p$. Each $p$ has its own $D_R(p)$.

$$
\begin{aligned}
D_R(p)&=\mathsf C^T R_p,\\
\mathsf Z^{[x,\boldsymbol q]}
&=\sum_p R_p^T \mathsf C L_p
 =\sum_p D_R(p)^T L_p,\\
\mathsf A^{[i_1]}&=\sum_x\sum_{\boldsymbol q}\mathsf Z^{[x,\boldsymbol q]}.
\end{aligned}
$$

The CPU uses this association for all input spins. When reflection is
available, it can select the member of a pair with the narrower logical
$k_4$ support. The table shows the views used for each $p$.

| Buffer | Storage used by this stage |
| --- | --- |
| $\mathsf C$ | Column-major $r_3\times r_4$, equivalent to row-major $\mathsf C^T$ |
| $R_p$ | Row-major $r_3\times M$, boundary index $m$ contiguous |
| $D_R(p)$ | Row-major $r_4\times M$, boundary index $m$ contiguous |
| $L_p$ | Row-major $r_4\times N$, boundary index $n$ contiguous |

An ordinary stored $\mathsf C$ block requires no packing or physical
transpose. The row-major DGEMM uses `NoTrans` for both operands, dimensions
$(r_4,M,r_3)$ and leading dimensions $(r_3,M,M)$. With $\alpha=1$ and
$\beta=0$, BLAS overwrites $D_R(p)$ without a preceding zeroing pass.
A reflected view of a half-stored $S_C$ block may first need a logical
transpose buffer.

The BLAS dispatch checks that the dimensions fit the CBLAS interface and
that the **aggregate dense work over all $p$ slices** satisfies

$$
2N_{25}r_3r_4M\geq131072.
$$

It then issues one ordinary DGEMM per $p$. Below the threshold, custom
loops clear the $D_R$ stack, skip zero $\mathsf C$ coefficients and apply
contiguous SIMD updates over $m$.

### Stacking rows for the final update

One local block supplies $N_{25}r_4$ reduction rows, indexed by
$(p,\text{local }k_4)$. The CPU packs matching rows of $D_R(p)$ and $L_p$
into two column-major GEMM operands with the reduction index contiguous.
In the rectangular workspace, `batch.L` holds the left GEMM operand
$G_1[P_{\mathrm{cap}},M]$ from $D_R$, and `batch.R` holds the right
operand $G_2[P_{\mathrm{cap}},N]$ from $L$. These field names describe
the order in the final matrix multiplication.

Several blocks can occupy successive row segments. A flush updates

$$
\mathsf A^{[i_1]}\leftarrow\mathsf A^{[i_1]}+G_1^T G_2
$$

using only the $P_{\mathrm{used}}$ populated rows. Stacking lengthens
the dot products and reuses each output tile across many contributions.

The public default batch target is 512 rows. A batch flushes before the
next block would overflow it and at task completion. An individual block
larger than the target grows the buffer to fit. The expert setting also
permits 128, 256, 1024 and 2048. Zero selects the public default.

The rectangular update selects a kernel according to the following conditions.

| Condition | Final kernel |
| --- | --- |
| $\min(M,N)\geq8$ and $2P_{\mathrm{used}}MN\geq32768$, with dimensions and pitches representable by CBLAS | Column-major DGEMM, `Trans`/`NoTrans`, $\alpha=1$, $\beta=1$ |
| Smaller work, a skinny boundary matrix, or dimensions outside the BLAS integer range | Custom $4\times4$ output-tile kernel |

The DGEMM dimensions are $(M,N,P_{\mathrm{used}})$. Its operand leading
dimensions are both $P_{\mathrm{cap}}$, and its output leading dimension
is $M$. It accumulates directly into the existing output panel.

In the $4\times4$ kernel, each reduction step loads four values from each
operand and updates sixteen independent accumulators,

$$
g_{ab}\leftarrow g_{ab}+(G_1)_{ha}(G_2)_{hb},\qquad 0\leq a,b<4.
$$

The $h$ loop uses an OpenMP SIMD reduction over those accumulators. Boundary
columns are padded with zeros to multiples of four, so the arithmetic loop
has no partial-tile tests. Only the final stores check the actual output
bounds. This amortizes loads across several products while avoiding a BLAS
call for very small matrices.

### Reflection and the triangular microkernel

After validating the boundary reflection and channel-value maps, the CPU
maps columns $\beta=(i_4,i_5)$ into the row order $(i_5,i_4)$. The resulting
matrix is symmetric in the two boundary pairs. It occupies one upper triangle
of $M(M+1)/2$ doubles for each $i_1$. Equal axis lengths alone do not
establish this symmetry.

For a distinct pair of blocks the CPU contracts one representative.
With the columns of $L$ permuted into row order, the packed panels supply
both orientations $(D_R,L)$ and $(L,D_R)$. This yields $\mathsf Z+\mathsf Z^T$
in the mapped coordinates. A self-reflected block supplies the same two
orientations with a factor $1/2$, giving $(\mathsf Z+\mathsf Z^T)/2$ and
avoiding double counting. The input tensors already carry the recoupling
phases.

The compact update multiplies two distinct operands. Its custom triangular
kernel defaults to $4\times4$ tiles and also supports $4\times8$ and
$8\times4$. These hold sixteen or thirty-two accumulators and reuse each
loaded value across a tile. Boundary columns are padded to a multiple of
eight. Only stores apply the upper-triangle condition and true boundary
limits, so the CPU needs no full square output.

### Scheduling and working memory

At fixed $(i_1,x)$, the two wings are cached across the local blocks that
reuse them. Each worker also retains scratch for $L,R,D_R$, small packed
booster panels and the final batch of GEMM operands. This separates wing reuse from the
short lifetime of the central local panels.

OpenMP tasks own an $i_1$ value and an interval of $x$ slices. Support-based
work estimates allow heavy $i_1$ panels to be split over $x$ when whole
panels would leave workers idle or badly imbalanced. High-cost tasks are
queued first and consumed with dynamic scheduling. The implementation does
not require a separate parallel region for every small output tile.

When tasks for one $i_1$ run on several workers, output panels are allocated
lazily for the worker/$i_1$ pairs actually used, then reduced after the
contraction. A bounded-memory fallback keeps one output panel per worker
and merges under a per-$i_1$ lock. Resident and streamed input plans use the
same reassociated tree. The memory planner and the mapping back to the
logical rank-five tensor are covered in [Execution and storage](execution.md).

## Coherent amplitude on the CPU

### Early booster projection

For coefficients in the vertex's recoupling bases, the coherent amplitude is

$$
A_{\mathrm{coh}}=
\sum_{i_1,\ldots,i_5}
C_1(i_1)C_2(i_2)C_3(i_3)C_4(i_4)C_5(i_5)
A_{i_1i_2i_3i_4i_5}.
$$

The amplitude is multilinear in the five coefficient vectors and uses their
entries without conjugation. Their construction is described in
[Coherent boundary states](coherent-states.md).

The public API accepts these five vectors directly through the
`compute_coherent_amplitude(spins, Dl, gamma, C1, C2, C3, C4, C5)` overload,
or constructs them from the boundary angles. Supplied vectors follow the
complete ascending admissible intertwiner ranges and are used without
normalization. Both forms share the contraction below and the configured C1
pruning policy. Geometric closure checking requires the angle-based form.

`compute_coherent_amplitude` contracts four coefficient vectors during
booster assembly according to

$$
\widetilde B_n(k_n,\ldots)
=\sum_{i_n}C_n(i_n)B_n(i_n,k_n,\ldots),\qquad n=2,3,4,5.
$$

The producer consumes a real booster recurrence slab while it is available
and writes the projected complex values. The contraction therefore loses
four external axes before forming its wings. It need not first build the
full unprojected booster tensors and then read them again to apply the
coefficients.

For each retained $i_1$, the CPU uses the same $T_1,T_2,L,R$ equations
as the fixed component, replacing $B_n$ by $\widetilde B_n$. The wings and
local panels become complex, while the five 6j tensors remain real.

### Complex row microkernels

The CPU complex buffers use separate contiguous real and imaginary arrays.
A real 6j coefficient $c$ scales both arrays independently. A complex
booster coefficient $\alpha=\alpha_R+i\alpha_I$ updates a row by

$$
\begin{aligned}
y_R&\leftarrow y_R+\alpha_Rz_R-\alpha_Iz_I,\\
y_I&\leftarrow y_I+\alpha_Rz_I+\alpha_Iz_R.
\end{aligned}
$$

The row loops fuse these updates. The central projection $\mathsf C L$
or $\mathsf C^T R$ applies real coefficients to both arrays. The tiled
implementation zeros only the active range shared by the two panels,
then updates contiguous $\ell_{25}$ intervals. It can reuse a stored
central block directly or materialize the logical view of a half-stored
block in worker scratch.

The final **unconjugated** complex dot has components

$$
\begin{aligned}
\Re d&=\sum_h(a_{R,h}b_{R,h}-a_{I,h}b_{I,h}),\\
\Im d&=\sum_h(a_{R,h}b_{I,h}+a_{I,h}b_{R,h}).
\end{aligned}
$$

Both sums are accumulated in one SIMD reduction. Replacing this with a
Hermitian inner product would change the physical contraction.
The coherent CPU dispatcher always uses one of the two projections,
including on the smallest blocks.

### Sharing work across the remaining intertwiner

The same $i_1$ appears in both $S_A$ and $S_E$. The CPU therefore keeps
this index on both branches until they meet in the central block.
With $\widetilde z$ denoting the complex block contribution, the final
two sums are

$$
g_{i_1}=\sum_{x,\boldsymbol q}\widetilde z^{[x,\boldsymbol q]}(i_1),
\qquad
A_{\mathrm{coh}}=\sum_{i_1} C_1(i_1)g_{i_1}.
$$

The real tensors $S_B,S_C,S_D$ are independent of $i_1$. At each $x$,
the CPU prepares their supports and the $\widetilde B_3,\widetilde B_4$
row descriptors once and shares them across a tile of active $i_1$ values.
Each tile member has its own $S_A,S_E,T_1,T_2$. Scratch-memory and cache
estimates bound the tile size.

The lane-based implementation accumulates partial values of $g_{i_1}$ in
`g_i1`. The default OpenMP loop flattens pairs $(i_1,\boldsymbol q)$ and
fuses the $C_1$ weighting into each worker's sum. Linearity lets it add
$C_1(i_1)\widetilde z^{[x,\boldsymbol q]}(i_1)$ directly, without storing
the whole vector $g$.

Exactly zero $C_1$ entries and unsupported $(i_1,x)$ combinations can be
omitted. Optional relative pruning of small nonzero $C_1$ entries is a
separate approximation, described in
[Execution and storage](execution.md#numerical-approximations). Memory
pressure can reduce sharing to a streamed calculation with one $i_1$ at a
time. The coefficient contraction and complex arithmetic stay the same.

## Coherent amplitude on the GPU

### A different elimination order

The GPU eliminates $i_1$ before the principal pipeline. To match the device
notation, this section uses the aliases

$$
\begin{aligned}
(a,k,i,j,v)&=(i_1,k_2,k_3,k_4,k_5),\\
(u,q,p,r,s,t)&=(\ell_{23},\ell_{24},\ell_{25},\ell_{34},\ell_{35},\ell_{45}).
\end{aligned}
$$

The scalar $q=\ell_{24}$ is one component of the CPU block label
$\boldsymbol q$. Uppercase $N_a,N_k,\ldots$ below denote the extents of
these axes. The GPU builds $K$ once for each $x$.

$$
K(v,k,p)=\sum_a C_1(a)S_A(x,a,v,p)S_E(x,a,k,p).
$$

<figure id="contraction-coherent-gpu-figure" class="theory-figure" markdown="1">

[![The GPU sums i1 into K, forms the four successive tensors X1 through X4 and contracts the remaining boosters and Wigner factor into a scalar.](assets/contraction-coherent-gpu.svg)](assets/contraction-coherent-gpu.svg)

<figcaption markdown="1">
**Figure 4. Direct coherent contraction on the GPU.** Nested slices show
the reuse of $K$ across $\ell_{24}$ and of $X_2$ across $\ell_{34}$.
At fixed $x$, the figure's $W^{[\ell_{24},\ell_{34}]}$ denotes
$W_x(\ell_{24},\ell_{34})$.
</figcaption>

</figure>

At fixed $q$, the first two stages form a matched product and sum over
$k=k_2$. For each $r=\ell_{34}$ the next two stages sum over
$u=\ell_{23}$ and $i=k_3$.

$$
\begin{aligned}
X_1^{[q]}(k,u,i,p)&=S_D(x,i,k,u,q)\widetilde B_2(k,u,q,p),\\
X_2^{[q]}(v,p,u,i)&=\sum_k K(v,k,p)X_1^{[q]}(k,u,i,p),\\
X_3^{[q,r]}(v,p,i,s)&=\sum_u X_2^{[q]}(v,p,u,i)\widetilde B_3(i,r,s,u),\\
X_4^{[q,r]}(j,s,v,p)&=\sum_i S_C(x,i,j,q,r,s)X_3^{[q,r]}(v,p,i,s).
\end{aligned}
$$

The fused tail contracts the last four tensors to obtain one scalar
per $(x,q,r)$. Summing these gives the coherent amplitude.

$$
\begin{aligned}
W_x(q,r)&=
\sum_{j,s,v,p,t}X_4^{[q,r]}(j,s,v,p)\widetilde B_5(v,p,s,t)
S_B(x,v,j,s,t)\widetilde B_4(j,t,q,r),\\
A_{\mathrm{coh}}&=\sum_{x,q,r} W_x(q,r).
\end{aligned}
$$

For a tile $\mathcal R$ of the $r$ axis, the implementation evaluates
$\sum_{r\in\mathcal R}W_x(q,r)$ directly. Each `W_x_tiles` entry stores
one such sum.

| Stage | Kernel or library operation | Reuse |
| --- | --- | --- |
| $S_A,S_B,S_D,S_E$ | Normalized device 6j recurrence | Once per $x$ |
| $K$ | Two real strided-batched DGEMMs, then interleave real and imaginary results | Shared by every $q$ and $r$ tile at that $x$ |
| $X_1$ | Pointwise real-times-complex kernel | Once per $q$ |
| $X_2$ | Binary complex cuTENSOR, reducing $k$ and retaining shared $p$ | Shared by the $r$ tiles |
| $X_3$ | Binary complex cuTENSOR, reducing $u$ and retaining shared $i$ | Current $r$ tile |
| $S_C,X_4$ | Tile-local device recurrence, then one real strided-batched DGEMM | Consumed by the tail |
| $W_x$ | Custom support-aware warp kernel and scalar reductions | Only scalar partials survive |

Forming $X_1=S_D\odot\widetilde B_2$ preserves the shared index $k_2$
until it can be summed against $K$ in a binary cuTENSOR contraction.

### Forming K with two real matrix products

For each $p$, weight and transpose $S_A$ into a real matrix of shape
$N_v\times N_a$, first using $\Re C_1$ and then $\Im C_1$. Multiply it by
the real $S_E$ matrix of shape $N_a\times N_k$. Each component uses
`cublasDgemmStridedBatched` with `NoTrans`/`NoTrans`, dimensions
$(N_v,N_k,N_a)$, $N_p$ batches, $\alpha=1$, and $\beta=0$.

The leading dimensions are $(N_v,N_a,N_v)$ and the batch strides are
$(N_vN_a,N_aN_k,N_vN_k)$ doubles. The two real outputs are interleaved into
complex $K[v,k,p]$, with $v$ contiguous. This keeps the 6j inputs real and
reuses the weighting scratch between the two passes.

### cuTENSOR layouts and plan reuse

$X_1$ is written directly with fast-to-slow axes $[k,u,i,p]$. The cuTENSOR
outputs use $[v,p,u,i]$ for $X_2$ and $[v,p,i,r,s]$ for $X_3$. In
particular, the flattened pair $(v,p)$ is contiguous in $X_3$.
The $\widetilde B_3$ descriptor views the existing $[i,u,s,r]$ booster storage with
explicit strides, so selecting an $r$ tile does not require a fresh
transpose of the booster.

Plans and workspaces are prepared once for a device contraction and reused
across slices. There is an $X_2$ plan, an $X_3$ plan for a full tile, and,
when necessary, an $X_3$ plan for a shorter last tile. The operations request
FP64 computation and use identity operands, with no conjugation. The
application fixes this graph but does not prescribe the internal cuTENSOR
tile or vendor microkernel.

### X4 as one real DGEMM

The central recurrence writes $S_C[j,i,z]$ directly, with $j$ contiguous
and $z$ flattening the local pair $(r,s)$. For each $z$, the complex $X_3$
array has shape $(N_vN_p)\times N_i$. Its ordinary interleaved complex
storage can also be read as a real matrix with twice as many rows, with
row coordinate $c+2\widehat{vp}$, where $c=0,1$ selects the real or
imaginary component and $\widehat{vp}=\widehat v+N_v\widehat p$.

Thus both components are computed together as

$$
X_{4,z}^{\mathrm{real\ view}}=S_{C,z}\left(X_{3,z}^{\mathrm{real\ view}}\right)^T,
\qquad
(N_j\times N_i)\,(2N_vN_p\times N_i)^T.
$$

The call is one `cublasDgemmStridedBatched` with `NoTrans`/`Trans`,
dimensions $(N_j,2N_vN_p,N_i)$, and one batch per $z$. Its leading
dimensions are $(N_j,2N_vN_p,N_j)$. Its batch strides are
$(N_jN_i,2N_vN_pN_i,2N_jN_vN_p)$ doubles. Again $\alpha=1$, $\beta=0$.

The output uses real storage with axes $[j,c+2\widehat{vp},z]$.
For a given $(j,v,p,z)$, the real and imaginary parts are separated by
$N_j$ doubles. Consecutive $k_4$ values sit next to one another for the
tail, so the output requires no repacking. The transpose leaves the
imaginary signs unchanged.

### The fused tail microkernel

The tail multiplies $X_4$, $\widetilde B_5$, $S_B$ and $\widetilde B_4$
as it accumulates the sums. One CUDA block is a warp of 32 threads.
Each block handles the following ranges.

- 32 flattened $(j,r)$ positions, one owned by each lane
- Up to 16 flattened $(s,v)$ pairs
- Eight $t=\ell_{45}$ values

Each lane holds eight complex dot accumulators for its $t$ values. Before
the $p$ loop, triangle-derived descriptors restrict the $p$ interval for
$k_5$, the live $i=k_3$ and $j=k_4$ intervals of the central block, and the
allowed $(k_5,\ell_{35},\ell_{45})$ and
$(k_4,j_{14},\ell_{45})$ combinations. The central $k_3$ interval
only needs a nonemptiness check because $X_4$ already includes the sum over $k_3$.
Warp ballots skip a pair with no live lanes or no live $t$ values. These are
exact tests of admissibility, independent of the magnitudes of the entries.

For each surviving $p$, a lane reads its own complex $X_4$ value. Up to eight
lanes load the corresponding $\widetilde B_5$ values,
then warp shuffles broadcast them. Each live lane updates its eight complex
dots with FP64 fused multiply-add operations. After the $p$ sum, the result
is weighted by real $S_B$ and accumulated over the assigned $(s,v)$ pairs.

Shared memory holds a $32\times8$ real plane and a $32\times8$ imaginary
plane, 4096 bytes in total. At the end, each lane multiplies its eight
accumulated values by $\widetilde B_4$ and sums $t$. A shuffle-down
reduction sums the 32 lanes. Lane zero writes one complex partial for the
whole block. The calculation keeps the ordinary bilinear complex product
throughout.

The operands are laid out for these accesses. $\widetilde B_5$ is packed once into
separate real and imaginary planes with $t$ contiguous, then $p$, then
$(s,v)$. Packing frees the original device booster buffer.
$S_B$ is repacked after each $x$ recurrence with $j$ contiguous, then
$(s,v)$, then $t$. The $X_4$ layout already matches the lanes and needs
no conversion.

If $N_r^{\mathrm{tile}}$ is the current $r$-tile size, the number of scalar
partials is

$$
\left\lceil\frac{N_jN_r^{\mathrm{tile}}}{32}\right\rceil
\left\lceil\frac{N_sN_v}{16}\right\rceil
\left\lceil\frac{N_t}{8}\right\rceil.
$$

Two GPU reductions collapse the partials to a tile scalar. A 256-thread
grid-stride reduction produces at most 1024 block sums, then one
256-thread block finishes the sum. The tail and reducers use no
floating-point atomics. The reduction tree is fixed for each launch.
Different tile sizes, GPUs or vendor-library plans can still give
different rounding.

### Overlapping recurrence, middle, and tail

Real wing symbols are generated once per $x$ on the GPU. The central
$S_C$ recurrence generates only the current fixed-$q$ tile in $r$, in the
layout consumed directly by $X_4$. This avoids uploading full 6j tensor
families and retaining a dense central tensor for every lifted index.

Four streams coordinate the pipeline.

| Stream | Work |
| --- | --- |
| Preparation | Wing generation, $K$, and per-$q$ $X_1,X_2$ |
| Central recurrence | Generate the next $S_C$ tile |
| Middle | cuTENSOR $X_3$ and DGEMM $X_4$ |
| Tail | Fused tail and scalar reductions |

Each pipeline slot owns its central slab, $X_4$ slab, support descriptors,
and reduction buffers. A central-ready event allows the middle to read
$S_C$. An $X_4$-ready event allows the tail to start. A slot-free event
prevents the next tile from overwriting an unfinished tail. Additional
ordering protects the shared $X_2/X_3$ buffers and workspace when moving
to the next $q$.

The default three slots allow recurrence, middle, and tail to overlap on
different tiles. Memory planning chooses an $r$-tile size and includes
workspace, slot storage, and temporary booster-repacking peaks. A memory
failure can reduce the slot count from three to two to one, retaining the
same contraction graph. The call fails if the minimum tile cannot fit.

With multiple GPUs, each worker owns its inputs and persistent workspaces,
and dynamically claims $x$ slices. The host stores each result by $x$
position and combines the scalars in increasing $x$ order, using
`long double` accumulators. No tensor intermediate crosses between GPUs.

## Full tensor on the GPU

### Device-generated wing operands

The full-tensor route retains the boundary axes and uses real arithmetic.
For fixed $x$ and a tile of $i_1$ values, it prepares

$$
\begin{aligned}
W_1(k_5,\ell_{45},i_5,k_4,\ell_{25},\ell_{35})
&=S_B(x,k_5,k_4,\ell_{35},\ell_{45})
B_5(i_5,k_5,\ell_{25},\ell_{35},\ell_{45}),\\
W_2(k_2,\ell_{23},i_2,k_3,\ell_{25},\ell_{24})
&=S_D(x,k_3,k_2,\ell_{23},\ell_{24})
B_2(i_2,k_2,\ell_{23},\ell_{24},\ell_{25}).
\end{aligned}
$$

Recurrence kernels multiply the normalized 6j sequences by the boosters
while those sequences are in shared memory. They write $W_1/W_2$ directly
in the layout required by cuTENSOR. Separate global $S_B$ and $S_D$ tensors
are not materialized for these wing products. The fused producers assign
structural zeros as well as allowed values, avoiding a separate pass to clear the operand.

Binary real cuTENSOR contractions of $W_1$ with $S_A$ and $W_2$ with $S_E$
reduce $k_5$ and $k_2$ and produce $T_1$ and $T_2$. In fast-to-slow order,
their outputs are

$$
\begin{aligned}
T_1 &: [\ell_{45},i_5,k_4,\ell_{25},\ell_{35},i_1],\\
T_2 &: [\ell_{23},i_2,k_3,\ell_{25},\ell_{24},i_1].
\end{aligned}
$$

Neither $W_1$ nor $W_2$ depends on $i_1$. All values in the same
$i_1$ tile share both products. The implementation rebuilds them for
each $(x,i_1\text{ tile})$ iteration. Splitting the recurrences over
$\ell_{25}$ also repeats some computation but parallelizes the product
writes.

The two streams have separate cuTENSOR plans and workspaces. They can
generate the fused operands concurrently and wait for the boundary
$S_A,S_E$ data before contraction. The calls use FP64 computation,
$\alpha=1$ and $\beta=0$. The detailed GPU profile retains the diagnostic
key `t3_seconds` for compatibility. It measures the $T_2$ reduction
over $k_2$, stored internally as `t2_seconds`.

### Choosing which side receives C

Return to $\boldsymbol q=(\ell_{24},\ell_{34},\ell_{35})$ and $p=\ell_{25}$.
As on the CPU, $R_p$ has $r_3$ rows and $M=n_\alpha$ boundary columns,
and $L_p$ has $r_4$ rows and $N=n_\beta$ columns. For each block the GPU
chooses one of the following associations.

| First product | Matrix contribution $\mathsf Z^{[x,\boldsymbol q]}$ | Reduction rows |
| --- | --- | --- |
| $\mathsf C L_p$ | $\sum_p R_p^T(\mathsf C L_p)$ | $N_{25}r_3$ |
| $D_R(p)=\mathsf C^T R_p$ | $\sum_p D_R(p)^T L_p$ | $N_{25}r_4$ |

The estimates count a multiplication and an addition as two operations.
They include the central transform and the final dense accumulation,
omitting the common cost of forming $R_p$ and $L_p$.

$$
\begin{aligned}
F_L&=2N_{25}r_3(r_4N+MN),\\
F_R&=2N_{25}r_4(r_3M+MN).
\end{aligned}
$$

The kernel forms $\mathsf C L_p$ when $F_L<F_R$ (association 1).
Otherwise, including ties, it forms $D_R(p)$ (association 0). Both
the boundary dimensions and the internal supports affect the choice.

The mathematical matrix $\mathsf C[k_3,k_4]$ has $r_3$ rows and $r_4$
columns. Device storage has $k_4$ contiguous, so a column-major view
of that buffer represents $\mathsf C^T$. The kernel `produce_D_R_dmma_kernel`
uses this layout to apply $\mathsf C^T$ to $R_p$. The alternative
`produce_CL_dmma_kernel` applies $\mathsf C$ to $L_p$.

Each nonempty block descriptor records its support ranges, association
and row count. The scheduler packs the rows of successive descriptors
into two GEMM operands, keeping each descriptor intact. This skips
unsupported outer blocks while allowing regular dense inner products.

### FP64 panel-producing microkernels

The custom producers sum $B_3T_2$ over $\ell_{23}$ to form $R_p$ and
$B_4T_1$ over $\ell_{45}$ to form $L_p$. The selected producer applies
the central transform on chip. Both write the final values directly
into the column-major slabs consumed by cuBLAS.

Before these kernels run, $B_3,B_4,T_2,T_1$ are packed with the contracted
$\ell_{23}$ or $\ell_{45}$ coordinate contiguous, boundary intertwiner
axes tiled in groups of eight, and the contracted extent padded to a
multiple of four. Invalid boundary lanes are zero-filled. This arrangement
makes the arithmetic inside each tile regular.

On `sm_80` and newer architectures, a warp computes an $8\times8$
boundary tile with FP64 WMMA fragments. Each matrix instruction advances
through four contracted values in an $8\times8\times4$ fragment, with
double-precision inputs and accumulators. The $R_p$ tile multiplies
$B_3$ and $T_2$ panels. The $L_p$ tile multiplies $T_1$ and $B_4$ panels.
The arithmetic stays in double precision throughout.

A block has eight warps, or 256 threads. For a plain producer, each warp
owns one internal intertwiner value and computes its 64 boundary-pair
values. A shared output tile reorganizes those values for row-contiguous
slab writes. The plain producer reserves 512 doubles, or 4 KiB, of dynamic
shared memory.

The transformed producer completes three steps.

1. Form a panel of up to 64 source intertwiner values by 64 boundary pairs
   in shared memory.
2. Stage a central-matrix tile with up to eight output intertwiner rows.
3. Multiply it by the shared source panel, then scatter the transformed
   values directly into the corresponding GEMM rows.

The eight warps divide the 64 boundary columns into groups of eight. The
shared-memory allocation comprises $64\times64$ source values,
$8\times64$ central values, and $8\times64$ output values, totaling 5120 doubles
or 40 KiB per block. When the source support fits within 64 values, the
source panel is reused for all output-intertwiner tiles. Larger supports
are processed in chunks of 64, accumulating their contributions. The
64-value capacity bounds scratch memory while preserving the full sum.

Below `sm_80`, the same layouts and supports feed an FP64 SIMT implementation.
Threads own individual output elements and perform register-accumulated
scalar dots over the contiguous lifted coordinate. Transformed producers
cooperatively build the shared source panel and then perform the
central-weighted dots, with the same 64-source and eight-output tiling.
The older-architecture path uses no FP64 WMMA instructions. cuBLAS and
cuTENSOR still select their own kernels for the separate library stages.

Producer launches use grid-stride work distribution with a default grid
ceiling proportional to eight times the device's multiprocessor count.
That setting limits queued blocks. Shared-memory and register usage
determine actual occupancy.

### Materialized slabs and strided-batched DGEMM

Let $H$ be the slab row capacity and $K\leq H$ the number of populated
rows. Here $K$ is the GEMM reduction length. For each $i_1$ the device
buffers `L_` and `R_` store the column-major operands $G_1[H,M]$ and
$G_2[H,N]$. The letters in the buffer names denote their positions in
GEMM. The rows hold $(D_R(p),L_p)$ for association 0 or
$(R_p,\mathsf C L_p)$ for association 1.

Let $a$ be the position of $i_1$ within its tile and $h$ a slab row.
For the boundary-pair positions $m,n$ the addresses are

$$
\begin{aligned}
\operatorname{offset}_{G_1}(a,h,m)&=aHM+h+Hm,\\
\operatorname{offset}_{G_2}(a,h,n)&=aHN+h+Hn.
\end{aligned}
$$

The reduction rows are contiguous. The following parameters specify
the final `cublasDgemmStridedBatched` call.

| Parameter | Value |
| --- | --- |
| Operand flags | `Trans`, `NoTrans` |
| Matrix dimensions | $(M,N,K)$ |
| Leading dimensions | $(H,H,M)$ |
| Batch strides, in doubles | $(HM,HN,MN)$ |
| Batch count | Current number of $i_1$ values |
| Product scale | $\alpha=1$ |

This performs one $G_1^T G_2$ update per $i_1$. Combining many local-block rows
turns numerous small contributions into fewer longer matrix products.
There is no additional global packing step between the custom producers
and DGEMM.

Two slab pairs let the producer streams fill one pair while a GEMM stream
consumes the other.
Ready events protect the consumer, and free events protect subsequent
writes. A slab flushes when it becomes full, the next descriptor does not
fit, or the current $x$ slab ends. Rows can accumulate across local work groups
and $x$ values within that slab.

For rectangular output, the first update uses $\beta=0$ and later updates
use $\beta=1$ in the persistent output matrix. For compact output, each
DGEMM uses $\beta=0$ in dense scratch, followed immediately by a reflection
fold into the compact result. The scratch does not need to be zeroed
before a $\beta=0$ call.

### Reflection folding and memory planning

The reflection gate validates boundary spins, actual channel-value maps,
and compatible central supports. When valid, it executes one
representative per local-block orbit. The dense update supplies both the
direct boundary coordinate $(i_2,i_3,i_4,i_5)$ and its reflected coordinate
$(i_5,i_4,i_3,i_2)$ to the compact output. A self-reflected block carries a
factor $1/2$ on the produced left operand to compensate for the two terms
in that fold.

Mapping $(i_4,i_5)$ to $(i_5,i_4)$ puts the columns in the row order.
The result then occupies $M(M+1)/2$ values per $i_1$. General inputs use
every supported logical block and retain a rectangular $M\times N$ panel
through the same GPU route.

The planner chooses an $i_1$ tile, an $x$ slab, the GEMM row capacity,
and either resident or streamed central 6j storage. Resident $S_C$ can be
reused across $i_1$ tiles. The streamed plan generates $S_C$ for fixed
$(x,\ell_{24})$ and bounded $\ell_{34}$ tiles. Memory estimates include
both slab pairs, cuTENSOR workspaces, wing operands, output storage, and
temporary peaks during booster expansion and packing. Every selected
capacity must fit the largest indivisible descriptor.

The public default row-capacity request is 8192. Memory-pressure retries
can reduce it to 4096 and 2048 while preserving the graph. Plan
selection favors fewer GEMM flushes and central-generation calls, then
other measures of repeated work. General and reflection-compatible inputs
both keep their complete supported sums.

Multiple GPUs receive disjoint contiguous $i_1$ ranges. Each device owns
its booster inputs and contracts all required $x$ slices for its range.
Their rank-five output pieces can therefore be assembled without a
cross-device tensor reduction. Within a device, contributions from
successive $x$ slabs are combined into its output range.

## Arithmetic order and performance choices

All these trees compute the same truncated network with the stated
boundary contraction. Support intersections and validated reflection maps
remove mathematically redundant work. Padding, tiling, batching, and
memory-driven streaming change how the work is executed. Optional
coefficient pruning is a separate numerical approximation.

The BLAS thresholds and tile sizes above are current implementation
choices. They express the balance between dispatch overhead, arithmetic
reuse and memory traffic on the selected hardware.
In particular, outer OpenMP parallelism and any internal BLAS threading
both affect CPU resource use.

Floating-point association differs between a direct dot, a projected
panel, a tiled reduction, and a vendor matrix product. Dynamic CPU task
assignment can also change which partial sums are grouped together. A
fixed final reduction order alone does not make all routes bitwise
identical. Use the library's accuracy criteria to compare results across
contraction trees and hardware.

## Implementation map

The source separates preparation, local kernels, scheduling, and library
calls. The table links each stage to its implementation.

| Part | Source |
| --- | --- |
| Fixed CPU wing products | [AmplitudePackedContraction.cpp](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/amplitude/AmplitudePackedContraction.cpp) |
| Fixed CPU general local tree | [AmplitudePackedContractionGeneral.cpp](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/amplitude/AmplitudePackedContractionGeneral.cpp) |
| Real row microkernels and selector | [AmplitudePackedContractionQLocal_ReflectionQOrbit.hpp](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/amplitude/AmplitudePackedContractionQLocal_ReflectionQOrbit.hpp) |
| Coherent CPU kernels and scheduling | [AmplitudePackedCoherentI1Batch.hpp](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/amplitude/AmplitudePackedCoherentI1Batch.hpp), [implementation](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/amplitude/AmplitudePackedCoherentI1Batch.cpp) |
| Full CPU BLAS and tile kernels | [CpuContraction.cpp](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/full_tensor/CpuContraction.cpp), [support kernels and options](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/full_tensor/CpuContraction.hpp) |
| CPU BLAS interface and tuning defaults | [CpuBlas.hpp](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/core/CpuBlas.hpp), [LowLevelTuning.hpp](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/core/LowLevelTuning.hpp) |
| Coherent GPU pipeline and library calls | [CoherentGpuBackend.cu](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/gpu/CoherentGpuBackend.cu) |
| Coherent GPU tail and support masks | [CoherentGpuSupportKernels.cuh](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/gpu/CoherentGpuSupportKernels.cuh), [packing and reductions](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/gpu/CoherentGpuKernels.cuh) |
| Full GPU planner, slabs, and DGEMM | [FullTensorSemiFusedGpuBackend.cu](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/gpu/FullTensorSemiFusedGpuBackend.cu) |
| Full GPU WMMA/SIMT producers and fold | [FullTensorSemiFusedGpuKernels.cuh](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/gpu/FullTensorSemiFusedGpuKernels.cuh), [tile constants](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/gpu/FullTensorSemiFusedGpuTypes.cuh) |
| Full GPU wing descriptors | [FullTensorSemiFusedCuTensor.hpp](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/gpu/FullTensorSemiFusedCuTensor.hpp) |
| Shared device recurrences and fused operands | [CoherentGpuRecurrence.cu](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/gpu/CoherentGpuRecurrence.cu) |
| Reflection validation | [FullTensorQReflectionOrbitPlan.cpp](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/full_tensor/FullTensorQReflectionOrbitPlan.cpp) |

The [weighted 6j generator](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/amplitude/AmplitudePackedSJTensors_HalfSjC.cpp)
assigns the phases and dimension factors used in the scalar network.
