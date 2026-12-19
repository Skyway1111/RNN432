# Why the gates reopen

## Two inputs

Sort the units by input sign. Write the inputs as \(x=s u,\ y=t u\), where
\(u=|x|\) and \(s=\pm1\). Use \(a=(a_+,a_-)>0\) for absolute input
weights, \(p=(p_+,p_-)>0\) for absolute differences of the two output rows,
and \(R\) for the recurrence. This analysis requires the differences
\(O_1-O_0=(-p_+,p_-)\). For the column \(j\) selected by \(s\), put

\[
 l=-R_{+j}a_j/a_+,\quad h=R_{-j}a_j/a_-,\quad
 A=a_+p_+,\ B=a_-p_-,\quad S=A+B,\quad
 c=(Al+Bh)/S,\quad \lambda=AB(h-l)/S .
\]

The second minus first logit is
\(u(B[h-t]_+-A[t-l]_+)\). For \(\lambda\ge0\) the winner depends only
on which side of \(c\) contains \(t\). The two gates overlap on
\((l,h)\), where their difference is exactly \(Su(c-t)\). Increasing
\(\lambda\) at fixed \(c,a,p\) moves column \(j\) along
\(T_i=1/(a_jp_i)\). Only rays with a single active gate see a margin
change. That change is positive on a correct ray.

Let \(\theta=\arctan t\). On each half-plane the angular mass is
\(d\theta/(2\pi)\), and \(u=r\cos\theta\). For the upper and lower
sides take \((k,D,E)=(1,A,B)\) and \((-1,B,A)\). Put
\(G(q)=\mathbb E[r/(1+\exp(rq))]\). If \(s\) lies in the overlap then
the pressure from this half-plane is

\[
 F=-\partial_\lambda\mathbb E L=
 \sum_k\int_{k(t-c)>\lambda/E}
 \cos\theta\,G\!\left((D|t-c|+\lambda)\cos\theta\right)
 \frac{d\theta}{2\pi}.
\]

On any misclassified outer segment subtract \(\mathbb E[r]\) from
\(G\). This matters after a reset with \(c\ne s\). The finite formula
uses only the weights and radial law. The initial steep-slope value at
\(c=s,\lambda=0\) is \(\log(2)(1/A+1/B)/(4\pi)\) for every law here,
because \(\int_0^\infty G(q)dq=\log 2\).

## Three regimes

A scaled chi radius has density \(C_\nu r^{\nu-1}e^{-\nu r^2/4}\)
with \(C_\nu=2(\nu/4)^{\nu/2}/\Gamma(\nu/2)\) and second moment two.
Changing variables to \(rq\) gives
\(G(q)\sim C_\nu\Gamma(\nu+1)\eta(\nu+1)q^{-\nu-1}\), where
\(\eta\) is the Dirichlet eta function. Integrate in \(d=k(t-c)\).
For fixed slope ratio, \(1\ll\lambda\ll\min(A,B)\) gives

\[
 F\sim K_\nu\lambda^{-\nu},\quad
 K_\nu=\frac{C_\nu\Gamma(\nu)\eta(\nu+1)}{2\pi}
 (1+c^2)^{(\nu-2)/2}\sum_k\frac1D\left(\frac E S\right)^\nu.
\]

Indeed the remaining integral has integrand
\((1+(c+kd)^2)^{(\nu-2)/2}(Dd+\lambda)^{-\nu-1}\).
Putting \(d=\lambda z/D\) makes the angular factor constant in the limit.
For \(\nu=2\) it is already constant at every width. This explains the
unusual range of the Gaussian cubic approximation. With fixed mobility and
slopes, accumulated rate \(\tau\) gives
\(\lambda^{\nu+1}\simeq(\nu+1)K_\nu\tau\) after the initial transient.
The shell \(r=\sqrt2,\ c=s\) instead gives
\(\sum_k\log(1+\exp(-\lambda S/E))/(4\pi D)\) for
\(\lambda^2\ll\min(A,B)\), hence logarithmic opening in that regime.

### An elementary bound at finite width

Keep the finite angular factors and approximate only the radial integral.
With \(y=\lambda/(Dd+\lambda)\), \(r_0=\lambda/D\), set
\(Q(y)=y^2+((c-kr_0)y+kr_0)^2\). Then \(q=\lambda/\sqrt{Q}\) and

\[
 U_\nu=\frac{C_\nu\Gamma(\nu+1)\eta(\nu+1)}{2\pi\lambda^\nu}
 \sum_k \frac1D \int_0^{E/S}y Q(y)^{(\nu-2)/2}\,dy ,\quad
 0\le 1-F/U_\nu\le
 \frac{\nu(\nu+1)(\nu+2)\eta(\nu+3)}{4\eta(\nu+1)}
 \frac{\max Q}{\lambda^2}.
\]

This follows from \(1-e^{-x}\le x\) in the scaled radial integral.
Convexity puts the maximum at an endpoint. The two integrals for
\(\nu=2,4\) are polynomial. For \(\nu=1\), write \(Q=a y^2+2by+r_0^2\).
A primitive is \(\sqrt Q/a-b\,\mathrm{asinh}((ay+b)/r_0)/a^{3/2}\).
The bound assumes \(\lambda>0\) and correct outer rays.

### Large relative width

Now hold the slopes fixed and let \(\lambda\) grow. Set \(z=\lambda/d\),
\(b=\sqrt{(1+kc z/\lambda)^2+(z/\lambda)^2}\). The exact same integral becomes

\[
 \lambda^2 F=\frac1{2\pi}\sum_k\int_0^E
 z b^{-3}G((D+z)/b)\,dz
 \longrightarrow \frac1{2\pi}\sum_k\int_0^E zG(D+z)\,dz.
\]

Even the shell eventually has inverse-square pressure. Its coefficient can
be extremely small. This limit describes rays close to \(x=0\).

## From force to an update

The constrained trial fixes \(a,p,c=s\), initializes \(\lambda=0\), and
keeps the checkpoint denominator \(\rho_i=\sqrt{\hat v_i}+\epsilon\).
The projected momentum follows \(m'=0.9m+0.1\,\partial_\lambda L_B\).
The update is \(-\eta_t m'/\sum_i T_i^2\rho_i\). The scalar forecast
substitutes the exact population derivative. The unconstrained cubic control
uses the earlier Euclidean mobility \(\sum_i T_i^2/\rho_i\,/\,\|T\|^4\).

For the free forecast use coordinates \((a,p,R)\), center Jacobian \(J\),
diagonal inverse denominator \(D\) doubled on \(p\), and
\(U=DJ^\top(JDJ^\top)^{-1}\). Integrate the mean gradient and its
second moment in each constant-gate sector. Project slow velocities with
\(I-UJ\) as in emergence #1691. The steep-slope center curvature is
\(H=S\mathbb E[r]/(4\sqrt2\pi)\).
The linearized center has a two-lag recurrence with eigenvalues
\(e_i\) of \(H JDJ^\top\) and coefficients
\(1+\beta-(1-\beta)\eta_t e_i,-\beta\). For its force noise covariance
\(Q\) in that basis, solving the lag-one covariance equations gives

\[
 V_{ij}=\frac{\eta_t Q_{ij}}{
 e_i+e_j-\eta_t(1-\beta)e_i e_j/(1+\beta)
 +\beta\eta_t(e_i-e_j)^2/(1-\beta^2)} .
\]

The force variance before multiplying by \(JDJ^\top\) on each side is
diagonal. Entry \(j\) is
\(H(2\log 2-1+2\mathbb E[r\log\cosh(r S \delta c_j/(2\sqrt2))]/\mathbb E[r])/1024\).
This follows by integrating the squared logistic residual on the two sides
of the shifted boundary. Use Gaussian \(\delta c\) with covariance \(V\)
and iterate five times. Include the corresponding variance in Adam's
second moment. In the mean gradient add
\(H\sum_j \nabla^2c_j (UV)_{\cdot j}+\tfrac12\nabla H\,\mathrm{tr}V\),
up to terms removed by projection. The field uses the population radial
laws and approximates fast fluctuations locally. Actual batch normalization,
discrete masks and evolving denominators remain possible sources of error.

## What is held fixed

Each batch starts with iid Gaussian vectors. N keeps them. L and H use the
absolute value of a new standard normal and the norm of the original two
plus two new coordinates. S has constant radius. Q is the three-node
Gaussian quadrature rule for Rayleigh density divided by radius, reweighted
by radius. It matches powers −1 through 4 in population. Assign its atoms
by the original radius quantile, then shift and scale to the original batch
mean and energy. All other transformed laws match the batch energy by scaling.
Finite-batch matching changes the marginal laws slightly.

For the A and B interventions every ray receives two positive radii with
weights summing to one. Set \(\mu=\mathbb E\chi_n,\ l=\alpha\mu,
h=(n-\mu l)/(\mu-l)\) and \(p_l=(h-\mu)/(h-l)\). Use
\(\alpha=1/16,1/2\). The two mixtures have identical first and second
moments on each ray, including after common RMS scaling. If \(z\) and
\(J_z\) are logits and their parameter Jacobian on the unit ray, the
conditional gradient at fixed weights is
\(J_z^\top(\mathbb E[r\,\mathrm{softmax}(rz)]-\mathbb E[r]e_y)\).
The label term cancels in A minus B for any task, width and sequence
length. Different weights on later steps need their own gradients.

## Transfer to more than two logits

On a ray of length \(\sqrt n\), use normalized radius \(\rho=r/\sqrt n\).
Let \(J_z\) be the logit Jacobian there and put \(f(\rho)=\rho\,p(\rho)\),
\(p=\mathrm{softmax}(\rho z)\). At fixed weights the paired pressure is
\(g=\mathbb E J_z^\top(\mathbb E_A f-\mathbb E_B f)\). The two laws agree
on every polynomial of degree at most two. Interpolate \(f\) at their
four atoms. Only the leading coefficient survives, so the difference is
\(\Delta\mathbb E[\rho^3]\) times the third divided difference. This equals
\(\Delta\mathbb E[\rho^3]\,\mathbb E[f'''(T)]/6\), where \(T\) is a
uniform random convex combination of the four radii. For
\(b=z-p^\top z,\ v=\sum p_i b_i^2,\ k=\sum p_i b_i^3\),

\[
 f'''_i(t)=3p_i(b_i^2-v)+t p_i(b_i^3-3b_iv-k).
\]

The cubic arm evaluates this at two temperatures matching the first three
moments of \(T\). It tests whether a smooth local representation suffices.
The full forecast uses the exact four temperatures. Both integrate over
independent directions and account for the recurrent response to the
changed probabilities by

\[
 H=\mathbb E J_z^\top\mathbb E_{(A+B)/2}
 [\rho^2(\mathrm{diag}(p)-pp^\top)]J_z,\qquad
 \delta m'=.9\delta m+.1(g+H\delta W).
\]

Apply Adam’s scheduled rate, bias correction, decay and fixed starting
denominator to this difference. No labels enter the forecast. Changes of
gates, the Jacobian and denominator are left to the real trials. The
larger-size experiment tests this part of the mechanism independently
of any specific gate geometry. For the changed-answer test, adding the
forecast displacement to the actual B endpoint gives the predictor access
to the shared underlying trajectory.

At the two leading classes, indexed 1 and 2 after sorting, write
\(f=\mathbb E_A[\rho p]-\mathbb E_B[\rho p]\). Its sum is zero.
The orthogonal components in score space are

* \((f_1-f_2)(e_1-e_2)/2\),
* \((f_1+f_2)(1/2,1/2,-1/(n-2),\ldots,-1/(n-2))\),
* the remaining differences among the lower scores.

These components can oppose one another after multiplication by \(J_z^\top\)
and accumulation by Adam. The matched pair control gives the first component
the full batch gradient edit norm after this multiplication.

## Why the two mixtures reverse

For a positive unit-ray margin \(q\), put \(\Delta G=G_A-G_B\) for the two
weighted mixtures at \(n=2\), before the common batch multiplier. At zero
their first two radial moments cancel, leaving
\(\Delta G(q)=\Delta\mathbb E[r^4]q^3/48+O(q^5)<0\) for small positive
\(q\). Mixture A has the smallest radius, so it dominates at large \(q\).
For these particular mixtures there is exactly one positive crossover.

To see this, put \(a=l_A h_A,\ b=l_B h_B,\ C=a+b+2n,\ D=n(a+b)+2ab\).
For \(\omega_j=(2j+1)\pi,\ x_j=q^2/\omega_j^2\), direct substitution gives

\[
 \Delta G(q)=-2q\frac{(n-\mu^2)(b-a)}{\mu^2}
 \sum_{j\ge0}\frac{x_j(C-Dx_j)}
 {\omega_j^2\prod_{r\in\{l_A,h_A,l_B,h_B\}}(1+x_j r^2)}.
\]

Indeed \(\tanh(u)/u=\sum_{j\ge0}8/(\omega_j^2+4u^2)\). Expand
\(\sinh(ut)/(u\cosh u)\) on \(0<t<1\) in the sines
\(\sin(\omega_j t/2)\) and evaluate at \(t=1\) to obtain this identity.
Use \(1/(1+e^{rq})=(1-\tanh(rq/2))/2\) and
\(\mathbb E[r^2/(1+xr^2)]=(n+xl^2h^2)/[(1+xl^2)(1+xh^2)]\).
The coefficient above follows since \(l+h=(n+lh)/\mu\).

For \(0<q\le q_0=\pi\sqrt{C/D}\) every summand is nonnegative, some
strictly positive. For larger \(q\), \(-G'/G\) averages
\(r\,\mathrm{sigmoid}(qr)\) with weights proportional to
\(p_r r/(1+\exp(qr))\). In B this is at least
\(l_B\,\mathrm{sigmoid}(q_0 l_B)\). In A the high-to-low weight ratio
is bounded by \(h=p_h h_A(1+\exp(-q_0l_A))\exp(-q_0(h_A-l_A))/(p_l l_A)\),
so the slope is at most \((l_A+h h_A)/(1+h)\). The latter bound is
strictly smaller. Thus \(G_A/G_B\) increases to infinity after \(q_0\).
The script `switch.py` evaluates these separated bounds and solves for the root.

The threshold applies to the local derivative. A population integral
can mix both signs and Adam accumulates previous forces. To perturb the
margin independently of the label coefficient use
\(\mathrm{CE}(\kappa z,y)/\kappa\). This sends \(G(q)\) to
\(G(\kappa q)\) in the gradient. The center curvature stays fixed at leading
order while the width of the noisy region scales as \(1/\kappa\).
Using \((\kappa H,\kappa S,JDJ^\top/\kappa)\) in the covariance calculation
keeps the same eigenvalues with force-noise variance divided by \(\kappa\)
after restoring the original units.

The forecasts for A and B approximate gradient variances with an individual
random radius per ray. The interventions average both radii on each ray.
This affects the second-moment and center-noise approximations. The gradient
mean and the fixed-weight label cancellation are exact for either construction.

## Same radii, different connections

Within a batch of \(2m=1024\) directions, assign A to \(m\) rows, giving
priority to positive first inputs, and B to the rest. Then reverse the
assignment. Both batches have identical weighted radius multisets, every
angle gets the same mean and second moment, and the label term is unchanged.
A random half and its complement give two sham assignments.

If \(K\) first inputs are positive, \(|K-m|\) directions get the other
sign's preferred mixture. Since \(K\sim\mathrm{Binomial}(2m,1/2)\),
the mean mismatched fraction is \(\epsilon={2m\choose m}/2^{2m+1}\).
By symmetry the gradient field for the positive first-input column is
\((1-\epsilon)g_A+\epsilon g_B\), and the negative column gets the
opposite mixture. The free forecast integrates both together, so input and
output weights can carry changes across columns. A single scalar rate for
the entire network cannot directly distinguish the columns.

## Which part of the displacement changes answers?

Let \(D\) be the inverse Adam denominator at the fork and \(H\) the
probability curvature used above. In coordinates \(D^{-1/2}\delta W\)
the unforced, fixed-rate momentum recurrence for eigenvalue \(\xi\) of
\(D^{1/2} H D^{1/2}\) has characteristic polynomial
\(z^2-(1+\beta-(1-\beta)\eta\xi)z+\beta\), ignoring decay and bias
correction. The lower oscillatory threshold is
\(\eta\xi>(1-\sqrt\beta)^2/(1-\beta)\). Call the eigenspace above it
fast and the rest slow. These are fixed projections defined before
training continues. They need not be orthogonal in ordinary weight space.

For an observed difference \(a=W_A-W_B\), its independent replicate
\(a'\), and projector \(P\) in original weight coordinates, the
replacement intervention tests \(W_A+P(a'-a)\). Equal-size versions
multiply this edit by the smaller of the two projected edit norms divided
by its own norm. Testing the two projections of \(a\) itself instead
uses \(W_B+Pa\). Each comparison is measured against the actual
B-to-A changes, counting the new class exactly.

## Steering one connection at 432 weights

Fix the selected recurrent coordinate \(i\) before seeing treatment
batches. The forecast maps a constant gradient contrast \(g\) to
\(\delta W_{64}=L g\). The momentum recurrence makes \(L\) a linear
combination of symmetric matrices \(D(HD)^k\), including decoupled
weight decay and the changing schedule. One evaluation at \(g=e_i\)
therefore yields \(v=L^\top e_i\).

On an input direction compute \(s=f^\top J_z v\), using the difference
of the two weighted probability derivatives and the logit Jacobian at
the fork. If \(\sigma(x)=\pm1\) chooses which mixture goes to the first
arm and the second gets its complement, the predicted change at \(i\)
is \(\mathbb E[\sigma s]\). The balanced assignment maximizing this
linearized objective gives A to the top half by \(s\), B to the bottom
half. Its value is the mean absolute deviation from the sample median.
This gives a training rule without the labels or any future data. The
comparison uses \(v=-e_i\) to maximize only the initial negative gradient.

To isolate propagation through the rest of the network, write the live
gradient as the per-ray midpoint plus a signed half-difference. Mask the
half-difference at the selected coordinate before both Adam moment updates.
The target's common gradient still changes as the rest of the network
changes. To optimize this indirect route, use \(v-v_i e_i\) in the
selector as well. Conversely, mask all other coordinates to isolate the
direct route. The gradient masks are synthetic interventions. The full
unmasked trials correspond exactly to weighted training examples.
