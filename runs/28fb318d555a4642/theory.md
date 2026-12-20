# What the outer Latin grid removes

Condition on the 240 equally likely placements of the first two leaders and the latest of the three.
The exact Gaussian sweep obtains hit masses by intersecting the nine required logit inequalities on each
affine ReLU interval. Let $f_r(u)=t(1-\sum_b h_b)$ be the reweighted **error** for placement $r$.
The ten independent uniforms encode fourth place, leader gap, remaining upper spacing, six lower
order statistics and the permutation of the seven lower positions. The last leader has already been
integrated. The target here truncates each normal above 5.5 as in the production rule.
The sweep follows from weights. Expectations over $u$ below require integration or measurement.

## Exact covariance

Write $P$ for expectation on one axis, $P_n$ for averaging inside one of $n$ equal bins.
Group the $L$ roles with the same number $m$ of repeats. Set $C=P_m-P$ and $D=P_{mL}-P_m$.

* Different repeats of one role cannot use the same coarse bin. Averaging over the allowed bins gives
  $K_s=P-C/(m-1)$.
* Different roles draw coarse bins independently. If the bins match, with probability $1/m$, the second
  role cannot take the first role's subbin. Consequently $K_d=P-D/[m(L-1)]$.
* Distinct groups are independent. The random order of rows has no effect on complete grids.

For nonempty axis set $S$, let $C_S$ apply $C$ on those axes and $P$ on all others. Define $D_S$
analogously. Let $V$ average $\mathrm{Var}(f_r)$ over the group,
$A_S$ average $\|C_S f_r\|^2$ and $B_S$ average $\langle D_S f_r,D_S f_s\rangle$ over **distinct**
ordered roles. Covariances use the tensor products of $K_s$ and $K_d$ with the constant removed.
Counting ordered pairs in the mean of role means gives, for $R=240$,

$$
\mathrm{Var}(\widehat e)=
\sum_{\mathrm{groups}}\frac{L}{R^2 m}
\left[V+\sum_{S\ne\varnothing}(-1)^{|S|}
\left(\frac{A_S}{(m-1)^{|S|-1}}+
\frac{B_S}{[m(L-1)]^{|S|-1}}\right)\right].
$$

Omit the entire $A$ sum at $m=1$ and the entire $B$ sum at $L=1$.
Higher orders need not help. Independent subbin jitter retains only the $A$ sum.
Stratifying just the gap retains only that axis. A single global Latin allocation uses
$P-(P_{Lm}-P)/(Lm-1)$ for all distinct rows, including rows of the same role.

The reported projections retain **every** same-role order. The joint density for such a pair,
relative to independent draws, is $(m/(m-1))^{10}$ times the indicator that no coarse bin matches.
For different roles retain the ten main effects. Cauchy–Schwarz and orthogonality bound the omitted
terms in the bracket by $V/[m(L-1)]$ in absolute value. This is a population bound. Its numerical
value uses an estimate of $V$ and does not bound sampling error. The global control has bound
$V/(Lm-1)$. The finite-design checks include every order for both pair types.

For each of two independent halves with $n$ draws a role uses the signed empirical measure
$\sum_i(f_i-\bar f)\delta_{u_i}/(n-1)$. Its expectation is $(f-Ef)\,du$.
Cross-products between halves estimate the kernel integrals without squaring histogram noise.
The leading across-role benefit on axis $j$ equals

$$
B_j=\|\overline{D_j f}\|^2-
\frac{\overline{\|D_j f\|^2}-\|\overline{D_j f}\|^2}{L-1}.
$$

The positive metric $M$ sums $A_j+\|\overline{D_j f}\|^2$ over axes.
Retention measures $1-\|z-\widehat z\|^2/M$ for that projected response $z$. It can be negative.
A fitted predictor uses the first half and is scored via $2\langle\widehat z,z_{second}\rangle-
\|\widehat z\|^2$. Population transfer between weight edits uses independent halves for both terms.

## What changes the answer

* **Label masses.** For constant error rates $e_b$ per role and band, the proxy is $t\sum_b e_b q_b$.
  It depends only on the gap and the remaining upper fraction. The integrated gap profile through
  quantile $u$ is $e_1 u^p + ((e_0+e_2)/2-e_1)\,2[1-(1-u^p)^{3/2}]/3$.
  The fraction profile has slope $2(e_0-e_2)/3$. The three basis vectors give an upper bound for
  *linear* label rules by projecting each role deviation on their coarse span and the mean on the
  joint coarse and subbin span. This grants arbitrary real coefficients.
* **Reordering.** When the fine grid is divisible by eight, moving eight equal blocks inside the
  corresponding coarse bins leaves $V$, the complete same-role term and the diagonal fine energy
  unchanged. In the leading across-role term only the squared norm of the mean can change.
  Sorting true block means together maximizes this block contribution by the rearrangement
  inequality. Fitted orders can fail. The within-block residual and higher interactions can change.
* **Gap proposal.** In physical gap CDF $x=2d-d^2$, let $g_r(x)=E[e_r\mid x]$ for unweighted
  conditional error $e_r$. Sampling density $q$ gives $t=1/q$. The proposal-dependent part of
  fixed-role iid risk is proportional to $\int E[e^2\mid x]/q(x)\,dx$. At $m=1$ in the fine-bin
  limit subtract $E_{r\ne s}[g_rg_s]$ inside the numerator. As $m$ increases without bound subtract
  $E_r[g_r^2]$ instead. All other univariate profiles integrate out the gap and are unchanged.
  For numerator $H$, Cauchy–Schwarz gives $q\propto\sqrt H$. Finite-grid performance is tested
  separately. For the power rule $x=u^p$, $t=p x^{1-1/p}$. For $x=(u+u^2)/2$, $t=1/2+u$
  and $q(x)=1/\sqrt{1/4+2x}$. Its endpoint densities 2 and 2/3 approximate the fitted
  within-role values 1.80 and 0.69.
* **Stopping.** A charge-dependent prefix can be biased. For paired complete and stopped errors
  $F,S$, $E[F]$ is the target. The unbiased MSE estimate is
  $s_S^2+\overline{(S-F)}^2-s_{S-F}^2/n$ across independent layouts. This uses no external accuracy
  reference. Full-grid variances use sample variance directly. All cap comparisons charge setup,
  all planned histories and the active kernel's prefix including any failed attempt.
