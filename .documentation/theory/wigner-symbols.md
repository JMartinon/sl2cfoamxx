<!-- SPDX-FileCopyrightText: 2026 Jeremy Martinon -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Wigner-symbol generation

The vertex network uses five tensors of Wigner $6j$ symbols. Coherent
intertwiners also require $3j$ symbols. The library generates complete
admissible rows in FP64. A row varies one spin or one independent magnetic
number, so a row of $N$ entries takes $O(N)$ work and storage. The
[booster recurrence](boosters.md) starts separately from a closed product
of Gamma and factorial factors evaluated in logarithmic form by
`ClosedKappaSeed.hpp`.

Following the approach of WIGSGLL, the library uses the nonlinear ratios of
[Luscombe and Luban, *Simplified recursive algorithm for Wigner 3j and 6j
symbols*](https://doi.org/10.1103/PhysRevE.57.7274) at the endpoints and the
linear Schulten–Gordon recurrence in the interior. The equations below use
physical labels. A unit step advances the doubled integer stored in the code
by two. Write $d_s=2s+1$ and $\tau_s=s(s+1)$.

## A complete 6j sequence

Tetrahedral symmetry moves the varying spin to the first position without
a phase. The row and its endpoints are

$$
f_q^{(6)}=\left\{\begin{matrix}q&a&b\\c&d&e\end{matrix}\right\},
\qquad
q_{\min}=\max(|a-b|,|d-e|),\qquad
q_{\max}=\min(a+b,d+e).
$$

The fixed triangles $(a,c,e)$ and $(b,c,d)$ must be admissible. Both
$q+a+b$ and $q+d+e$ must be integers. For all three families below we write
the recurrence for a row $w_q$ as

$$
A_q w_{q+1}+B_q w_q+C_q w_{q-1}=0.
$$

With $w_q=f_q^{(6)}$ and $q_{\min}>0$, the coefficients are

$$
\begin{aligned}
G_{a,b}(q)&=\sqrt{[q^2-(a-b)^2]\,[(a+b+1)^2-q^2]},\\
E(q)&=G_{a,b}(q)G_{d,e}(q),\\
A_q&=q E(q+1),\qquad C_q=(q+1)E(q),\\
B_q&=d_q\bigl[\tau_q(\tau_a+\tau_b-2\tau_c+\tau_d+\tau_e-\tau_q)
+(\tau_d-\tau_e)(\tau_a-\tau_b)\bigr].
\end{aligned}
$$

If $q_{\min}=0$, then $a=b$ and $d=e$. Dividing the equation by
$q(q+1)$ at positive $q$ gives coefficients that extend to the origin,

$$
\begin{aligned}
Q(q)&=q\sqrt{[(2a+1)^2-q^2]\,[(2d+1)^2-q^2]},\\
A_q&=Q(q+1),\qquad C_q=Q(q),\\
B_q&=d_q[2(\tau_a-\tau_c+\tau_d)-\tau_q].
\end{aligned}
$$

For a row with at least two entries the first step is therefore
$f_1^{(6)}/f_0^{(6)}=(\tau_c-\tau_a-\tau_d)/(2\sqrt{\tau_a\tau_d})$.

## Stable reconstruction from the two endpoints

A direct recurrence across the whole row can amplify a small roundoff
error in a decaying tail. Starting at each endpoint, the code propagates
ratios inward,

$$
s_q=\frac{w_q}{w_{q+1}}=-\frac{A_q}{B_q+C_qs_{q-1}},\qquad
r_q=\frac{w_q}{w_{q-1}}=-\frac{C_q}{B_q+A_qr_{q+1}}.
$$

The terms outside the row drop out because $C_{q_{\min}}=A_{q_{\max}}=0$.
Each sweep accepts finite ratios of magnitude at most one. A small
denominator or a larger ratio ends the sweep. The linear recurrence
covers the remaining entries, including zeros where a ratio is undefined.

The implementation sets one entry to unity after the lower ratio tail.
It reconstructs that tail by multiplication, advances across the interior
and attaches the stored upper ratios. This avoids division by a small
matching value. A single final scale enforces orthogonality. For the $6j$
row the normalization and upper-endpoint sign are

$$
\sum_q d_q d_c (f_q^{(6)})^2=1,\qquad
\operatorname{sgn} f_{q_{\max}}^{(6)}=(-1)^{a+b+d+e}.
$$

These conditions also determine a single-entry row. The implementation
uses fused multiply-add operations and preserves the sign of an endpoint
that underflows to zero. The sign fixes the phase of the entire row.

The normalization always uses the full admissible interval. For example,
$\left\{\begin{smallmatrix}x&1&1\\1&1&1\end{smallmatrix}\right\}$
has entries $(-1/3,1/6,1/6)$ for $x=0,1,2$. Even if a second triangle
$(0,1,x)$ in the network selects only $x=1$, all three entries enter the norm.

## 3j sequences for magnetic sums

The CPU prepares both types of $3j$ recurrence coefficients using
`long double` intermediates, then stores the coefficients and generates the
rows in FP64. At fixed total magnetic number $M$, a cyclic column
permutation gives

$$
g_q^{(3)}=\begin{pmatrix}a&b&c\\q&M-q&-M\end{pmatrix},\qquad
\max(-a,M-b)\le q\le\min(a,M+b).
$$

The triangle $(a,b,c)$ must be admissible, with $|M|\le c$ and
$c-M,a-q,b-M+q$ integral. The coefficients for this row are

$$
\begin{aligned}
U(q)&=\sqrt{(a+1-q)(a+q)(b+M+1-q)(b-M+q)},\\
A_q&=U(q+1),\quad C_q=U(q),\quad B_q=\tau_a+\tau_b-\tau_c-2q(q-M).
\end{aligned}
$$

The normalization and phase are

$$
d_c\sum_q(g_q^{(3)})^2=1,\qquad
\operatorname{sgn}g_{q_{\max}}^{(3)}=(-1)^{a-b+M}.
$$

## 3j sequences across coupling channels

For fixed magnetic numbers $m,n$ on spins $a,b$, write

$$
f_q^{(3)}=\begin{pmatrix}q&a&b\\-m-n&m&n\end{pmatrix},\qquad
\max(|a-b|,|m+n|)\le q\le a+b.
$$

Here $|m|\le a$, $|n|\le b$, and $a-m,b-n,q+a+b$ are integers.
With $M=m+n$, the coefficients become

$$
\begin{aligned}
H(q)&=G_{a,b}(q)\sqrt{q^2-M^2},\\
A_q&=qH(q+1),\qquad C_q=(q+1)H(q),\\
B_q&=d_q[M(\tau_a-\tau_b)-(m-n)\tau_q].
\end{aligned}
$$

At $q_{\min}=0$ we have $a=b$ and $n=-m$. A row of two or more entries
starts with $f_1^{(3)}/f_0^{(3)}=m/\sqrt{\tau_a}$. For $m=0$ the code
can thus start the linear recurrence with $(1,0)$ before normalization.
The final conditions are

$$
\sum_q d_q(f_q^{(3)})^2=1,\qquad
\operatorname{sgn} f_{q_{\max}}^{(3)}=(-1)^{a-b+m+n}.
$$

Both $3j$ families enter [coherent boundary states](coherent-states.md).
After rotating the first spinor to the north pole, the first pair supplies
a spin row across intertwiner channels. The second pair supplies a magnetic
row for each channel.

## From sequences to supported tensors

The recurrence variable is chosen to fit the surrounding tensor loops.
The varying label can differ from the network's sliced index $x$. Symmetries of the 6j symbol
allow an internal intertwiner to occupy the first slot of $f_q^{(6)}$.
For example, packed wing generation can sweep $k_5$ or $k_2$ while
holding $x$ and the relevant virtual spins $\ell_{ab}$ fixed.

The CPU reuses coefficient structure as well as output workspaces. The two
pair factors forming $E(q)$ depend on fewer labels than the complete 6j
symbol, so reusable pair-factor sequences are retained in a thread-local
cache. Each factor carries a small correction to its leading floating-point
value. Prepared recurrences also separate the diagonal into a part
independent of $c$ and a part proportional to $\tau_c$.
Changing that fixed label then reuses the off-diagonal coefficients.

Each generated sequence is normalized on its full admissible range. The
filler then selects the intersection with the requested channel support,
applies the required dimension and recoupling-phase factors, and writes the
result into a locally dense tensor block. The resulting $S_A,\ldots,S_E$
include the weights applied to the bare symbols $\widehat S_A,\ldots,\widehat S_E$.
Their supports also restrict the
booster outputs and the later contraction, as described in
[Theory and conventions](theory.md#supports-and-exact-structural-pruning).

## Generating the 6j tensors on the GPU

The 6j recurrences can run directly on the GPU. The coherent and full-tensor
GPU routes use this to minimize host-to-device transfers. The host supplies
the boundary labels, channel axes and other input data, while the large 6j
arrays are generated where they will be consumed. The GPU uses the same
admissible sequences, endpoint ratios, zero-endpoint branch, orthogonality
normalization and phase convention as the CPU.

Within a device block, compatible recurrences share prepared coefficients
and keep their working sequences in shared memory. The coefficient
calculation factors differences of squares to retain exact triangle-boundary
zeros and uses compensated square roots. Normalization and tensor weights
are combined when values are stored in the required device layout.

Generation follows the contraction's slices and tiles. Boundary wing
tensors are produced for the active $x$ slice, and the central $S_C$
tensor is produced in bounded virtual-spin slabs. In the full-tensor route,
some generators multiply newly computed 6j values by their booster values
before writing a contraction operand. This also avoids materializing and
reading a separate intermediate array. Device generation therefore reduces
both transfer volume and, where fusion applies, device-memory traffic.

The CPU constructs the coherent $3j$ rows and the boosters. GPU contractions
receive the resulting host data as described in
[Contraction algorithms](contractions.md).
