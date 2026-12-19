<!-- SPDX-FileCopyrightText: 2026 Jeremy Martinon -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Real booster recurrences and shared quadrature

Each of the four tetrahedra with a booster fixes four representation labels
$(\rho_t,j_t)$, with $\rho_t=\gamma(j_t+\eta)$ and $\eta=0$ or $1$.
Use the [local leg order](theory.md) at that tetrahedron.
A **block** is the collection of coefficients $B_4^\gamma(\boldsymbol j,\boldsymbol\ell;i,k)$
requested for these labels. The boundary intertwiner $i$, virtual
intertwiner $k$ and the lifts $\ell_t-j_t$ vary within the block. The leg
joining the gauge-fixed tetrahedron has zero lift.

[Speziale's spectral representation](references.md#booster-decomposition)
splits the four legs into the pairs $(1,2)$ and $(3,4)$. At each spectral
point $(\rho,\nu)$, the same pair table supplies both a boundary value
$\mathcal F_{12}^{\boldsymbol j}(i)=\mathcal F_{12}(j_1,j_2,i)$ and a lifted value
$\mathcal F_{12}^{\boldsymbol\ell}(k)=\mathcal F_{12}(\ell_1,\ell_2,k)$.
The second pair works the same way. With $N_{\mathrm{lift}}=\sum_t(\ell_t-j_t)$,
the real form of the integral is

$$
\begin{aligned}
 B_4^\gamma(\boldsymbol j,\boldsymbol\ell;i,k)
 ={}&
 \frac{\pi^2}{32}(-1)^{N_{\mathrm{lift}}}
 \sum_{\nu\geq0}^{\min\{i,k\}}s_\nu
 \int_{\mathbb R}\,\mathrm{d}\rho\,(\rho^2+\nu^2)
 \\
 &\times
 \mathcal F_{12}^{\boldsymbol j}(i)
 \mathcal F_{34}^{\boldsymbol j}(i)
 \mathcal F_{12}^{\boldsymbol\ell}(k)
 \mathcal F_{34}^{\boldsymbol\ell}(k).
 \end{aligned}
$$

The nonnegative sectors $\nu$ have the parity of $i$ and $k$, in unit
steps. The symmetry factor is $s_0=1/2$ and $s_\nu=1$ otherwise.
The tensor used in the contraction includes the dimension factor
$\widehat B_{ik}=\sqrt{d_i d_k}\,B_4^\gamma$ with $d_c=2c+1$.

## From one closed seed to a real table

For the first pair let $\nu_1=j_1,\nu_2=j_2$. The indices
$\boldsymbol J=(J_1,J_2,J)$ are the two current external spins and their coupled spin.
They obey

$$
\begin{gathered}
 J_1-\nu_1,\ J_2-\nu_2,\ J-\nu
 \in\mathbb Z_{\geq0},\\
 |J_1-J_2|\leq J\leq J_1+J_2,
 \qquad
 J_1+J_2+J\in\mathbb Z.
 \end{gathered}
$$

The recurrence starts at $(j_1,j_2,J_0)$, where
$J_0=\max(|j_1-j_2|,\nu)$ and $0\le\nu\le j_1+j_2$.
With the conventions of Section 4, the dimension-scaled reduced coefficient
$Z$ absorbs half the pair's spectral denominator. Its seed phase
$\phi_{12}$ cancels between the conjugate boundary coefficient and the
lifted coefficient. Each unit raising step adds one factor of $\mathrm i$,

$$
 Z(\boldsymbol J)=e^{\mathrm i\phi_{12}}\mathrm i^{q(\boldsymbol J)}
 \mathcal F_{12}(\boldsymbol J),\qquad
 q=(J_1-j_1)+(J_2-j_2)+(J-J_0).
$$

Only the real table $\mathcal F$ is propagated. Its seed is positive.
Later coefficients retain their signs, which are essential for cancellations.

At the minimal cell the remaining magnetic sum terminates and the
Chu–Vandermonde identity evaluates it in closed form. For $h=j_1+j_2$,
$d=j_1-j_2$ and $N=h-J_0$, define

$$
\mathcal Q_0
 =
 \frac{(2J_0)!}{
 \sqrt{
 (J_0+j_1-j_2)!(J_0-j_1+j_2)!
 (J_0+\nu)!(J_0-\nu)!
 }}
 \sqrt{
 \frac{(2j_1)!(2j_2)!}{
 d_{J_0}\,N!\,(h+J_0+1)!
 }}.
$$

$$
\begin{aligned}
 (a_1,a_2,a_3,a_4)
 &=\tfrac12\bigl(
  1+h-\nu,\,
  1+|d+\nu|,\,
  1+|d-\nu|,\,
  1+h+\nu
 \bigr),\\
 (b_1,b_2,b_3,b_4)
 &=\bigl(
  \rho_1+\rho_2,\,
  \rho_2-\rho_1,\,
  \rho_1-\rho_2,\,
  -\rho_1-\rho_2
 \bigr).
 \end{aligned}
$$

$$
E_{12,\nu}(\rho)
 =\prod_{m=1}^{4}
  \left|
   \Gamma\!\left(a_m+\frac{\mathrm{i}}{2}(\rho-b_m)\right)
  \right|,
 \qquad
 G_c(\rho)=|\Gamma(1+c+\mathrm{i}\rho)|.
$$

The real seed is

$$
\mathcal F_{12}(j_1,j_2,J_0)
 =
 \frac{
  \sqrt{d_{j_1}d_{j_2}d_{J_0}}\,\mathcal Q_0
 }{
  \pi\sqrt2\,
  |\Gamma(1+j_1+\mathrm{i}\rho_1)
   \Gamma(1+j_2+\mathrm{i}\rho_2)|
 }
 \frac{E_{12,\nu}(\rho)}{G_{J_0}(\rho)}.
$$

[ClosedKappaSeed.hpp](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/boosters/ClosedKappaSeed.hpp)
evaluates combined log magnitudes. Combining the Gamma factors before
evaluation removes apparent singularities in the original denominator.
The same formulas apply to the second pair after relabelling.

## Combining available predictions

The recurrences of [Anderson, Rączka, Rashid and Winternitz](references.md#lorentz-group-recurrence)
allow a cell to be reached by raising any of three spins. Let
$\boldsymbol t$ be the target and $\boldsymbol J=\boldsymbol t-\boldsymbol e_r$
the centre for branch $r$. Write $F=\mathcal F(\boldsymbol J)$ and
$F_{-a}=\mathcal F(\boldsymbol J-\boldsymbol e_a)$. After removing the phase,
that branch predicts

$$
 v_r=\frac{\alpha_r F-\beta_r F_{-3}-\eta_r F_{-1}-\delta_r F_{-2}}{L_r}.
$$

The [coefficient formulas](#the-three-general-recurrence-branches) below give the stencil.
Each usable branch has an admissible centre and nonzero $L_r$. The
predictions agree in exact arithmetic but inherit different rounding
errors. Using all available directions limits the amplification that can
occur when propagating along just one axis. Define

$$
 Q_a(s)=\sqrt{(s^2-\nu_a^2)(s^2+\rho_a^2)},\qquad
 (\nu_3,\rho_3)=(\nu,\rho),\quad Q_3=Q.
$$

With target spin $t_r$ on axis $r$, the energy-weighted update is

$$
 \mathcal F(\boldsymbol t)=\frac{\sum_r w_r v_r}{\sum_r w_r},
 \qquad w_r=\frac{Q_r(t_r)^2}{t_r^2(2t_r+1)}.
$$

A single admissible prediction is used directly. The two external weights
are independent of the integration node. The coupled weight varies with $\rho$.

The code first fills the minimal boundary and the exceptional zero-spin
diagonals described below. It protects those values and visits the remaining
targets in increasing $J_1$, then $J_2$, then $J$. At fixed $\nu$ the
predecessor addresses and spin-dependent factors are reused across nodes.
For $n_\nu$ nodes and $N_{\rm cell}$ physical entries, propagation costs
$O(n_\nu N_{\rm cell})$.

## One Gauss rule per spectral sector

Sharing quadrature nodes makes it possible to evaluate the two tables once
per node for the entire block. The Gamma recurrence
$G_J/G_{J-1}=\sqrt{J^2+\rho^2}$ absorbs the square roots in the coupled
ladder factors. By induction on the table, for $s=(\ell_a,\ell_b,J)$,

$$
\mathcal F_{ab}(s;\rho,\nu)
 = C_{ab}(s)\frac{E_{ab,\nu}(\rho)}{G_J(\rho)}P_s^{ab}(\rho),
 \qquad P_{s_{\min}}^{ab}=1,
$$

Here $C_{ab}$ is independent of $\rho$ and $P_s^{ab}$ has degree at most
$(\ell_a-j_a)+(\ell_b-j_b)+J-J_{0,ab}$. Let $I,K$ be the largest requested
$i,k$ in this block. Factoring out a common positive weight gives

$$
 \omega_{\nu;I,K}=
 \frac{E_{12,\nu}^2 E_{34,\nu}^2}{G_I^2 G_K^2}.
$$

For smaller $i,k$ the remaining ratios are polynomial as well,

$$
\omega_{\nu;i,k}(\rho)
 =\omega_{\nu;I,K}(\rho)
 \prod_{u=i+1}^{I}(u^2+\rho^2)
 \prod_{v=k+1}^{K}(v^2+\rho^2).
$$

The products run in unit steps. Including $\rho^2+\nu^2$, a degree
bound and sufficient Gauss order are

$$
 D_\nu=2+N_{\rm lift}^{\max}+2I+2K-2J_{0,12}-2J_{0,34},
 \qquad n_\nu=\left\lceil (D_\nu+1)/2\right\rceil .
$$

Three lifts can each be at most $\Delta\ell$, hence
$N_{\rm lift}^{\max}\le 3\Delta\ell$. This determines the order without
constructing monomial coefficients. Exactness through degree $2n_\nu-1$
applies in exact arithmetic for the measure used to construct the rule.

## Constructing and applying the rule

1. **Resolve the weight.** On $[-R,R]$ use 16-point Gauss–Legendre panels of width at most two, with breaks near the Gamma centres. These samples approximate the measure used to build the rule. Only the final Gauss nodes require the costly pair recurrences.
2. **Construct the Jacobi matrix.** In the scaled coordinate $x=\rho/R$, a discrete Stieltjes recurrence produces the diagonal and off-diagonal coefficients. Scaled arithmetic protects the small masses in the tails.
3. **Reuse neighbouring sectors.** Gamma shapes separated by integer steps are related by $\lvert\Gamma(z+1)\rvert^2=\lvert z\rvert^2\lvert\Gamma(z)\rvert^2$. The code derives sector rules from common parent measures using positive quadratic modifications where applicable.
4. **Recover the rule.** Eigenvalues give the nodes. Sums of squared orthonormal polynomials give the reciprocal weights. The built-in [tridiagonal solver](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/boosters/B4Tridiagonal.hpp) adapts LAPACK's [DSTERF](references.md#quadrature-and-tridiagonal-eigenvalues).
5. **Accumulate physical values.** The real tables already contain the Gamma weight. Divide the Gauss weights by that weight in logarithmic form to avoid counting it twice.

The radius used in step 1 is

$$
\begin{aligned}
 R={}&
 \gamma\bigl[\max\{j_1+j_2,j_3+j_4\}+2\eta\bigr]
 \\
 &+
 \max\left\{
  40,\,
  \frac{3}{2\pi}
  \left[
   22+N_{\mathrm{lift}}^{\max}+2I+2K+2\sum_{a=1}^{4}j_a
  \right]
 \right\}.
 \end{aligned}
$$

For step 3, multiplying a parent measure by $C[(x-t)^2+s^2]$
corresponds to a shifted QR factorization
$\mathsf J_m-(t+\mathrm i s)\mathsf I=\mathsf Q\mathsf U$.
With positive diagonal in $\mathsf U$ and $[\,\cdot\,]_{m-1}$ denoting the
leading principal block, the mass and Jacobi matrix become

$$
 M'_0=C\,U_{00}^2M_0,\qquad
 \mathsf J'_{m-1}=[\mathsf Q^*\mathsf J_m\mathsf Q]_{m-1}.
$$

Writing $\mathcal I_\nu$ for the integrand including the Plancherel
factor, step 5 evaluates

$$
\int_{\mathbb R}\mathcal I_\nu(\rho)\,\,\mathrm{d}\rho
 =
 \int_{\mathbb R}\frac{\mathcal I_\nu(\rho)}{\omega_{\nu;I,K}(\rho)}
                 \,\omega_{\nu;I,K}(\rho)\,\,\mathrm{d}\rho
 \simeq
 \sum_{q=1}^{n_\nu}
 \frac{\lambda_q}{\omega_{\nu;I,K}(\rho_q)}
 \mathcal I_\nu(\rho_q).
$$

At $\nu=0$ opposite nodes can be combined with the sector factor $1/2$
retained. Finite interval, discretization and floating-point errors remain
distinct from truncation of the six virtual-spin sums.

[Rule construction](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/boosters/B4AdaptedGaussian.hpp)
and [booster filling](https://github.com/JMartinon/sl2cfoamxx/blob/main/src/boosters/B4TensorFilling.hpp)
run on the CPU. Only entries required by the supported network are harvested.
Their recurrence dependencies can include other cells. In the coherent
case the boundary vector is contracted during harvesting, reducing the
complex arrays passed to the [contraction kernels](contractions.md).

## The three general recurrence branches

For compactness, let the predecessor cell be
$\boldsymbol J=(u,v,w)$, and define

$$
 S=u+v+w,
 \qquad
 a=w+u-v,
 \qquad
 b=w-u+v,
 \qquad
 c=u+v-w.
$$

Here $a,b,c$ refer only to the predecessor geometry. They are nonnegative integers for an
admissible predecessor triangle.

Let $\boldsymbol e_1=(1,0,0)$, $\boldsymbol e_2=(0,1,0)$, and
$\boldsymbol e_3=(0,0,1)$.
All three branches have the common form

$$
 \begin{aligned}
 L_r Z(\boldsymbol J+\boldsymbol e_r)
 ={}&
 \mathrm{i}\alpha_r Z(\boldsymbol J)
 +\beta_r Z(\boldsymbol J-\boldsymbol e_3)\\
 &+\eta_r Z(\boldsymbol J-\boldsymbol e_1)
 +\delta_r Z(\boldsymbol J-\boldsymbol e_2),
 \qquad r=1,2,3.
 \end{aligned}
$$

The five coefficients are real for physical arguments.
Their explicit expressions follow from Anderson et al.'s
Eqs. (19a)--(19c).

### Raising the first external spin
For the target $(u+1,v,w)$,

$$
\begin{aligned}
 L_1
 &=
 Q_1(u+1)
 \sqrt{\frac{(S+2)(S+1)(c+1)(a+1)}
 {(2u+1)(2u+3)}},
 \\
 \alpha_1
 &=
 \sqrt{b(S+1)}
 \left[
 -\frac{(u+1)\nu\rho}{w}
 +\frac{(w-v)\nu_1\rho_1}{u}
 +\frac{(u+1)\nu_2\rho_2}{v}
 \right],
 \\
 \beta_1
 &=
 \frac{u+1}{w}\sqrt{a(c+1)}\,Q(w),
 \\
 \eta_1
 &=
 \frac{u+1}{u}
 \sqrt{\frac{cab(b+1)}{(2u+1)(2u-1)}}\,Q_1(u),
 \\
 \delta_1
 &=
 -\frac{u+1}{v}
 \sqrt{\frac{2v+1}{2v-1}}
 \sqrt{(a+1)c}\,Q_2(v).
\end{aligned}
$$

### Raising the second external spin
For the target $(u,v+1,w)$,

$$
\begin{aligned}
 L_2
 &=
 Q_2(v+1)
 \sqrt{\frac{(S+2)(S+1)(b+1)(c+1)}
 {(2v+1)(2v+3)}},
 \\
 \alpha_2
 &=
 \sqrt{a(S+1)}
 \left[
 \frac{(v+1)\nu\rho}{w}
 -\frac{(v+1)\nu_1\rho_1}{u}
 -\frac{(w-u)\nu_2\rho_2}{v}
 \right],
 \\
 \beta_2
 &=
 \frac{v+1}{w}\sqrt{b(c+1)}\,Q(w),
 \\
 \eta_2
 &=
 -\frac{v+1}{u}
 \sqrt{\frac{2u+1}{2u-1}}
 \sqrt{(b+1)c}\,Q_1(u),
 \\
 \delta_2
 &=
 \frac{v+1}{v}
 \sqrt{\frac{ca(a+1)b}{(2v+1)(2v-1)}}\,Q_2(v).
\end{aligned}
$$

The sign of the imaginary term is included in $\alpha_2$ as written.

### Raising the coupled spin
For the target $(u,v,w+1)$,

$$
\begin{aligned}
 L_3
 &=
 \frac{Q(w+1)}{2w+1}
 \sqrt{(S+2)(S+1)(a+1)(b+1)},
 \\
 \alpha_3
 &=
 \sqrt{(S+1)c}
 \left[
 \frac{\nu\rho(u-v)}{w}
 +(w+1)
 \left(\frac{\nu_2\rho_2}{v}
       -\frac{\nu_1\rho_1}{u}\right)
 \right],
 \\
 \beta_3
 &=
 \frac{w+1}{w(2w+1)}
 \sqrt{abc(c+1)}\,Q(w),
 \\
 \eta_3
 &=
 \frac{w+1}{u}
 \sqrt{\frac{2u+1}{2u-1}}
 \sqrt{a(b+1)}\,Q_1(u),
 \\
 \delta_3
 &=
 \frac{w+1}{v}
 \sqrt{\frac{2v+1}{2v-1}}
 \sqrt{(a+1)b}\,Q_2(v).
\end{aligned}
$$

These formulas are evaluated only for a valid branch.
A term whose predecessor violates the triangle or parity conditions
is omitted before its coefficient is evaluated.
In particular, an absent predecessor is not implemented
by multiplying a singular coefficient by zero.
When a quotient such as $\nu_1\rho_1/u$ occurs at
$u=\nu_1=0$, its boundary value in the guarded expression
is zero. The same convention applies to the other axes.

## Minimal boundary families

If
$|\nu_1-\nu_2|\leq\nu\leq\nu_1+\nu_2$,
the initial cell already has all three spins at their
representation minima.

If $\nu_1>\nu_2+\nu$, the minimal cells instead form the
segment

$$
 (\nu_1,\nu_2+n,\nu_1-\nu_2-n),
 \qquad
 n=0,\ldots,\nu_1-\nu_2-\nu.
$$

Define

$$
 r_1(s)=\frac{2Q_1(s)}{s},
 \qquad
 r_2(s)=\frac{2Q_2(s)}{s},
 \qquad
 r(s)=\frac{2Q(s)}{s}.
$$

Their zero-spin boundary values are assigned zero when
needed. For $v+w=\nu_1$, the family is propagated by

$$
 Z(\nu_1,v+1,w-1)
 =
 \frac{r(w)}{r_2(v+1)}
 \sqrt{\frac{(v+\frac32)w}
 {(w-\frac12)(v+1)}}\,
 Z(\nu_1,v,w).
$$

If $\nu_2>\nu_1+\nu$, the corresponding segment is

$$
 (\nu_1+n,\nu_2,\nu_2-\nu_1-n),
 \qquad
 n=0,\ldots,\nu_2-\nu_1-\nu,
$$

with propagation

$$
 Z(u+1,\nu_2,w-1)
 =
 \frac{r(w)}{r_1(u+1)}
 \sqrt{\frac{(u+\frac32)w}
 {(w-\frac12)(u+1)}}\,
 Z(u,\nu_2,w),
 \qquad u+w=\nu_2.
$$

These are the minimal-boundary relations following from
Anderson et al.'s Eqs. (29)--(32), written along the direction
starting at the seed.
They are applied only while the target remains physical.
Equivalent reversed ratios can be used to describe the
same propagation.

Both transfers preserve $J_1+J_2+J$ and hence the phase level $q$.
Their real forms therefore follow by replacing $Z$ with
$\mathcal F$ without changing the displayed factors.

## Exceptional zero-spin diagonals

When one spin vanishes and the other two coincide,
lowering any single axis destroys the triangle.
The three general branches therefore cannot construct
these cells from their usual predecessors.
Anderson et al.'s Eqs. (25a)--(25c) provide separate recurrences
that advance the two equal spins simultaneously.

Introduce the sequences

$$
 \begin{array}{lll}
 z_s^{(0)}=Z(s,s,0),
 &\nu=0,
 &s_0^{(0)}=\max\{\nu_1,\nu_2\},\\
 z_s^{(1)}=Z(0,s,s),
 &\nu_1=0,
 &s_0^{(1)}=\max\{\nu_2,\nu\},\\
 z_s^{(2)}=Z(s,0,s),
 &\nu_2=0,
 &s_0^{(2)}=\max\{\nu_1,\nu\}.
 \end{array}
$$

Only sequences satisfying the spin parities are present.
Their initial values are supplied by the seed or the
minimal boundary families.

With real $r$ factors as in
the minimal boundary formulas, all three recurrences
can be written

$$
 \mathcal L_s^{(a)}z_{s+1}^{(a)}
 =
 \epsilon_a\mathcal H_s^{(a)}z_s^{(a)}
 -
 \mathcal P_s^{(a)}z_{s-1}^{(a)},
 \qquad
 \epsilon_0=-1,\quad
 \epsilon_1=\epsilon_2=1.
$$

Writing $f_s^{(a)}$ for the corresponding sequence of
$\mathcal F$ values, a diagonal step increases $q$ by two.
The real recurrence is therefore

$$
 \mathcal L_s^{(a)}f_{s+1}^{(a)}
 =
 -\epsilon_a\mathcal H_s^{(a)}f_s^{(a)}
 -\mathcal P_s^{(a)}f_{s-1}^{(a)}.
$$

The coefficient families
$\mathcal L_s^{(a)},\mathcal H_s^{(a)},\mathcal P_s^{(a)}$
are unchanged.
The existing rules for absent predecessors and zero-spin
quotients also apply to this real form.

For the coupled-spin-zero sequence,

$$
\begin{aligned}
 \mathcal L_s^{(0)}
 &=
 \frac{2(s+1)}
 {\sqrt{(2s+1)(2s+3)}}\,
 r_1(s+1)r_2(s+1),
 \\
 \mathcal P_s^{(0)}
 &=
 \frac{2s}
 {\sqrt{(2s-1)(2s+1)}}\,
 r_1(s)r_2(s),
 \\
 \mathcal H_s^{(0)}
 &=
 8s^2+8s+4-4\nu_1^2-4\nu_2^2
 +4\rho_1^2+4\rho_2^2-4\rho^2
 \\
 &\hspace{1cm}
 -\frac{8\nu_1\rho_1\nu_2\rho_2}{s(s+1)}.
\end{aligned}
$$

For the first-external-spin-zero sequence,

$$
\begin{aligned}
 \mathcal L_s^{(1)}
 &=
 \frac{2(s+1)}{2s+1}\,
 r_2(s+1)r(s+1),
 \\
 \mathcal P_s^{(1)}
 &=
 \frac{2s}{2s+1}\,
 r_2(s)r(s),
 \\
 \mathcal H_s^{(1)}
 &=
 8s^2+8s+4-4\nu_2^2-4\nu^2
 -4\rho_1^2+4\rho_2^2+4\rho^2
 \\
 &\hspace{1cm}
 -\frac{8\nu_2\rho_2\nu\rho}{s(s+1)}.
\end{aligned}
$$

For the second-external-spin-zero sequence,

$$
\begin{aligned}
 \mathcal L_s^{(2)}
 &=
 \frac{2(s+1)}{2s+1}\,
 r_1(s+1)r(s+1),
 \\
 \mathcal P_s^{(2)}
 &=
 \frac{2s}{2s+1}\,
 r_1(s)r(s),
 \\
 \mathcal H_s^{(2)}
 &=
 8s^2+8s+4-4\nu_1^2-4\nu^2
 +4\rho_1^2-4\rho_2^2+4\rho^2
 \\
 &\hspace{1cm}
 -\frac{8\nu_1\rho_1\nu\rho}{s(s+1)}.
\end{aligned}
$$

At the first step $s=s_0^{(a)}$, the predecessor
$z_{s-1}^{(a)}$ is absent, so
$\mathcal P_s^{(a)}$ is set to zero without evaluating
its displayed expression.
This is essential for
$s_0^{(0)}=\tfrac12$, where the formal denominator
$\sqrt{2s-1}$ vanishes.
At $s=0$, the quotient in $\mathcal H_s^{(a)}$ is also
assigned its guarded value zero.
The signs $\epsilon_a$ arise from
$R_{\mathrm A}=-\mathrm{i} r$ and the different signs in
the three exceptional relations.
