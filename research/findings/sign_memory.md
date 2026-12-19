# How much memory does a three-way comparison need?

> A three-way sign comparison needs three units at a single ordering and four at two orderings. One scalar can carry the history.

[Construction](../../experiments/sign_memory.py) · [Results](../../results/experiments/sign_memory.txt) · [Learned three-way choices](choices.md)

Consider the same bias-free recurrent architecture with three inputs.
Rank their **magnitudes** from largest to smallest. For a positive product
of signs, choose the middle position in this ranking. For a negative
product choose the smallest. This artificial rule forces a three-way
interaction. The ordinary median only needs the signs of the two largest
magnitudes to decide between those candidates.

## One ordering

Require a strict winner on all eight sign patterns at a fixed triple of
distinct positive magnitudes. With two units the input weights must have
opposite signs. Otherwise some sign pattern keeps the state zero. To
reverse the candidates their readout difference also needs opposite
signs. Both terms in the score difference then move in the same direction
as the last input varies, for every prefix. The required direction
reverses with the sign of the prefix product. This rules out width two
and hence width one.

At width three the [weights](../../experiments/sign_memory.py) work at
magnitudes (5, 3, 2). The smallest winning margin is 1/4.

## Two orderings with the same prefix

Give the first two inputs magnitudes $v,u$. The last magnitude can be
$l$ or $h$, where $0<l<v<h<u$. Require all sixteen decisions. For a
fixed signed prefix, the gap between the first and last scores must
alternate in sign at $-h,-l,l,h$. It is a sum of weighted ReLUs of the
last input. With only one positive coefficient, the positive set is
where one affine function beats a nonnegative convex function. This set
is an interval. Two separated wins require at least two positive
coefficients. The same argument requires two negative ones.

Four units suffice. Use the following input vector, recurrence and output
rows, with $[z]_+=\max(z,0)$.

$$a=(1,1,-1,-1),\quad b=(1,1/4,1/4,1),\quad w=(-1,2,0,1/2),$$
$$R=bw^T,\qquad O=(c,0,-c)^T,\qquad c=(2,-3,3,-2).$$

Only $s=w^T h$ crosses a time step. Starting at zero, compute
$h'=[bs+ax]_+$ and $s'=w^T h'$. At magnitudes (6, 9), the first state is
6 or 3 according to the first sign. A positive second input maps it to
$9-s/2$ and a negative one to $(9+s)/2$. This gives 6 for equal signs and
7.5 for opposite signs.

The first output $c^T[bs+ax]_+$ is odd in $x$. For $x>0$ it is
$-2x$ up to $s/4$, then $x-3s/4$ up to $s$, then $5s/4-x$.
Thus it is positive precisely between $3s/4$ and $5s/4$. For equal
signs the interval is (4.5, 7.5), and for opposite signs it is
(5.625, 9.375). Exactly one interval accepts 5 and the other accepts 8.
Changing the last sign reverses the choice. Integer arithmetic and a
separate PyTorch pass confirm all sixteen wins with minimum margin 1/2.

## Where the comparison works

Divide the magnitudes by $u$, so $u=1$. The two possible states after
equal signs form $A=\{1-v/2,1/2+v/4\}$. Opposite signs give
$B=\{1/2+v/2,1-v/4\}$. For all sixteen wins the lower magnitude must
enter both intervals for $A$ and lie below both for $B$. The higher one
must enter both for $B$ and lie above both for $A$.

$$3\max A/4 < l < \min(v,5\min A/4,3\min B/4),$$
$$\max(v,3\max B/4,5\max A/4)<h<\min(1,5\min B/4).$$

Both intervals have positive length exactly when $6/11<v<20/21$.
Sort the absolute values of four independent standard Gaussians. After
integrating out their largest value, the density on $0<l<v<h<1$ is
$192/[\pi^2(1+l^2+v^2+h^2)^2]$. Integrating it between these bounds
predicts **1.0161%** success. Direct evaluation gave 10,701 of 1,048,576
draws (1.0205%). The inequalities predicted every success and failure.

The construction is specific to this prefix order. Swapping the first
two magnitudes requires the zero output to win, which is impossible.
Whether training produces this particular scalar state is an open question.
