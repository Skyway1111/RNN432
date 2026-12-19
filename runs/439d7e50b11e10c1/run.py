"""memory-rank 439d7e50b11e10c1   base f8c1ec11f4931f59763e7967cc2545ec6df5f40d
Run at the repository root with PYTHONPATH=. "$SCIENCE" runs/439d7e50b11e10c1/run.py
Optional arguments are stage names. Requires g++ with C++20. CPU only, OMP2 BLAS1.

SCOPE  All M16,10 weights and archived trajectories are development, including
the six prefixes in f4d9596. New samples test fixed networks. The target here is
the network's first-argmax class, including mistakes. The task is second argmax.
h0=0, h'=ReLU(Wh h + Wi x), logits=Wo h10. Slots 0..9. No model exclusions.
Outside the integer proofs calculations are float64. Intersect winner intervals
over the complete last-token line, then subtract normal CDF endpoints. No z grid
in evaluation. D is disagreement under the SAME z, including identity of errors.
Rates in percent, differences in percentage points. ± 1.96 paired SE across
independent input rows or groups. Ratios use influence functions. Brackets give
pointwise Wilson 95%. Sampling uncertainty excludes weight and numerical error.

REGISTERED  H1 certify the six anchors at all cuts. H2 cut-nine example D2
5..7%, all >4%, order retains >25%, D>.1 pairs supply >50%. Frozen gates on
example overpredict by >50% and lose MAE to zero. Refreshing prefix gates
halves MAE. Top-two K1 bound >2% on example, >1% even with order. K2 >.3%
on all without order. H3 all median cut-nine counts <=2 at sigma>=.01, cut-six
full fraction <40%. Example median <=2 lower modes at D>=.001 at both cuts.
H4 after warmup D2 falls and its variance share rises in >=4/5 zoo runs.
Predict >2/3 of s2 26→27 gain from lower conditional bias squared. Point
thresholds. Repeats +1000. No tuning. Smoke 732000 excluded. A second smoke
on example used 1024 registered pairs per cut, 256 calibration and 64 groups.
These draws were skipped before generating the full first sample sizes. The
repeat has no overlap with the smoke. No numerical assertion failures.
"""

from hashlib import sha256
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time


def exact():
    from curves import NAMES, load
    from proof import certify

    print("""
EXACT  Scale each integer prefix and z by 1/max|prefix|. Positive homogeneity
preserves answers. proof.py clips class intervals at the center. For each of nine
disjoint brackets, direct integer checks at both endpoints on all 512 vertices
certify strict routes, order and endpoint winners. Induct on layers to extend
the fixed signs across the prism, where logits are linear. At each vertex also
check that the moving tie beats all outsiders. This is affine after substitution
z=R_i u, since the slope difference is constant and nonzero. Interpolate from
the vertices, then between the tie and either endpoint. Endpoint winners alone
would be insufficient. Every pair of prefixes in the cube disagrees between any
two different corresponding roots, with the same input ranks. The brackets are
in [-1,1]. Thus D >= ||R du||_1/6 >= c ||du||_inf, c=1/(6 max|inv(R)|).
The root rows come from finite differences with exact rational inverse and
determinant. Printed determinants and constants are rounded.

At any cut t=1..9 fix coordinates t+1..9 and share all later inputs. The t
columns are independent. Any exact deterministic state must separate the whole
open t-cube. Assuming the encoder is continuous in its d real coordinates and
the other tags are constant on some open subcube, invariance of domain gives
d>=t (pad with zeros to t). Keeping the t raw inputs attains this. No decoder
regularity needed. With tags fixed on the entire certified cube, Borsuk-Ulam
on its boundary forces equal states at opposite points for d<t. Hence worst
conditional error >= c*radius by triangle inequality, for z Gaussian after
the specified fixed continuation. This says little about mean error.

Each distinction persists on an open set of continuations. For joint a.e.
exactness Fubini then implies injectivity on a full-measure set of prefixes.
That still excludes a lower-dimensional encoder affine on an open patch with
constant tags (slice along its kernel). Invariance of domain alone does not
cover a.e. injectivity, discontinuous encodings, tags with no fixed patch,
finite input sets or approximation. The proof concerns exact real arithmetic.

In fact a single continuous real encoder at a single cut can be injective a.e.
without other regularity. Map coordinates by Phi into the unit cube. Remove
open neighborhoods of every rational on each axis, shrinking in n so their
total length tends to zero. The nested remaining compact products K_n have
full-measure union. Partition K_n into finitely many separated pieces of
diameter <1/n by rational cuts. Starting with a constant continuous function,
modify it uniformly by <e_n to distinct constants on those pieces. Refine the
partition until oscillations are <e_n/3, then interpolate in disjoint small
neighborhoods with continuous distance weights. Choose each next e below
half the last and one eighth of the minimum current separation of constants.
The uniform limit separates every distinct pair in the union. On each K_n
it has continuous inverse onto K_n, hence a measurable decoder on the union.
No such qualifier is needed for the exact all-real lower bound.
""")
    for name in NAMES:
        certify(name, load(name))


def registered(seed):
    from measure import groups, histories, pairs
    from spectra import spectra

    if seed == 732000:
        print("""
PAIRS  At t=3,6,9 preserve prefix top k and positions. Replace the other
coordinates by independent normals truncated below kth. For +order sort into
the original lower ranks. Both arms have original marginals. Shared Gaussian
tokens through step nine. True task and identical replay D=0. In frozen controls
evaluate the second input on the original route at each z, then allow either
the first nine masks or only the last mask to update. MAE predicts D per pair.
Extra controls use the calibration median or a weighted class-change check
at the conditional median of each of the three true task branches.
L/M/H means z below second, between, above maximum. Either lower means one
of the changed choices is outside {max,second,last}.

CODES  Given top two, optionally order too, draw eight iid residual prefixes.
A K-state message chosen before z partitions these eight. Integrate nonplurality
within each cell over z, minimize total over all partitions into <=K cells.
This empirical optimum is a lower bound IN EXPECTATION on every such encoder
and decoder. Upper estimates choose the closest of the fitted plurality curves
on each of eight fresh residuals, with the same random dictionary available to
both ends. No computational budget for encoders. Conditional sampling cost is
not a claim about speed.

HISTORIES  Given top two and z, the task is deterministic. Let p be the law
of the model class conditionally, y the one-hot target. Half the mean squared one-hot
error E is the misclassification rate. V = mean
(1-||p||²)/2 = mean D2/2. B = mean ||p-y||²/2 = E-V. Archive associations only.

SPECTRA  Each strict switch contributes a row phi(z) dz/du, from implicit
differentiation of the winning-pair margin along its route. D has first-order
change sum of absolute row projections. For spectra stack rows over m anchors
divided by sqrt(m). Raw omits phi. Count singular values >=.01. For lower-only
directions project out top two inputs, recompute right singular vectors. Compare
+/− min(.05,(second-third)/2) in each direction to a random orthobasis and
the third-rank axis. Average actual D over 24 fresh anchors at cut six. No
anchors needed at nine. The number above .001 depends on basis and tolerance.
""")
    pairs(seed, 65536, 8192)
    groups(seed, 8192)
    histories(seed, 32768)
    spectra(seed, 4096)


def geometry():
    from local import local

    print("""
EXPLORATORY  At the same dyadic nine-token samples, local.py uses integer
knot winners and extreme slopes, recursively checking the intersection of
endpoint leaders in each slab. A third leader splits the search. All gates,
knot winners, rays, ties and cap exclusions checked. Thus near this prefix the
winner sequence is fixed with simple switches. The exact local dimension on
|z|<=B equals the rank of roots there. Independent rows suffice to reconstruct
the entire sequence. Restrict to a nonsingular coordinate minor for necessity.
The B=4 omission costs <=2 Phi(-4)=.006335% locally. No common global chart.
""")
    local(732000, 4096)


def extra():
    from measure import coverage
    from training import training

    print("""
EXPLORATORY  The relaxed K-label decoder may choose the message after seeing z.
Its 128-draw empirical error integrates the votes outside the top K labels.
Upper uses only K greedy training medoids chosen by integrated disagreement.

Training decomposition uses common inputs across checkpoints. In CDF variables
the true segment lengths L,M,H have Dirichlet(8,1,1) law. One optimal cut drops
their minimum. For 0<=u<=1/3 the survival is (1-2u)^9 - 9u^8 + 26u^9.
The nested projection differences depend on the specified order of relaxations.
""")
    coverage(732200, 4096)
    training(732201, 65536)


def encoding():
    from bits import collisions
    from codec import verify_codec
    from compact import adaptive, compact, separation

    print("""
EXPLORATORY  Approximate the whole response at cut nine, before seeing z.
Allow arbitrary prefix computation. Cost is message bits only. Use u=Phi(z).
In each interval assign the label with the most mass. Dynamic programming
maximizes total agreement over partitions. Scores at fixed labels are piecewise
linear in ordered cuts, so a continuous optimum uses switch locations or
endpoints. On a grid it suffices to include both neighbors of each switch.
Equal cuts permitted. Baselines keep true labels second/9/max or arbitrary
earlier/9/earlier. The encoder may run the full prefix recurrence.
""")
    compact(732202, 65536)
    print("""
FROZEN FOLLOW-UP  Two cuts a<=b on 0..256 and three labels give 33153*1000
words. Rank via b*(b+1)/2+a. Test loss <1% and positive gap to the empirical
K=2 lower bound with top two AND order. For 12 simultaneous one-sided bounds
use Maurer & Pontil 2009 Thm 4 (https://arxiv.org/abs/0907.3740). Penalty
sqrt(2 s² log(2m/.05)/n)+7 range log(2m/.05)/(3(n-1)), m=12, group sample
variance s², range 1 for risk and 2 for gaps. Separate m=6 family for 22 bits.
""")
    separation(732203, 131072)
    print("""
EXPLORATORY  Let A be all responses or those with >=3 labels of mass >=.01.
If code error <=r on mass q inside A, same-message pairs from that mass, at
least q²/K by Cauchy-Schwarz, have D<=2r by triangle inequality. Thus for
every K-state encoder without side information,
P(error>r) >= P(A)-sqrt(K P(both in A and D<=2r)).
Integrate the best nonnegative lower bound at right endpoints. One-sided
Clopper-Pearson with Bonferroni across both kinds of counts, radii and models.
These are sampling bounds conditional on the numeric integration.
""")
    collisions(732204, 2**20)
    print("""
EXPLORATORY  A mixed code picks the lowest-loss response from three nested
grids. Use uniform probabilities or p_j=1-(1-j/G)^2. With G bins the two old
labels around 9 use <=81 binom(G+2,2) words. k strict changes with free tags
use 10*9^k binom(G-1,k). Merge empty/repeated segments. A fresh literal 22-bit
test uses simpler indexing, allowing unused words. The first two families
store ordered pairs with repetition. The third stores three strict interior
cuts from seven and four decimal class labels. The decoder sees only the word
and z. Confirm the same errors by a separate direct z draw per prefix.
""")
    adaptive(732205, 131072)
    verify_codec(732206, 262144)


def compare():
    from compact import separation

    print("""
FROZEN FOLLOW-UP  Same paired test on new groups, now with the literal 22-bit
word. Sampling bounds across this family of 12. Controls have the same refined
256-bin grid for sorted task or old/9/old. The free 25-bit control is uniform.
The encoder sees only the response curve obtainable from Wh h9 and weights.
""")
    separation(732207, 131072, mixed=True)


def cost():
    own, child = (resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return (
        sum(r.ru_utime + r.ru_stime for r in (own, child)),
        time.monotonic() - START,
        max(r.ru_maxrss for r in (own, child)),
    )


if __name__ == "__main__":
    START = time.monotonic()
    ROOT = Path(__file__).resolve().parent
    CACHE = tempfile.TemporaryDirectory(dir=ROOT)
    sys.dont_write_bytecode = True
    os.environ.update(
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        TMPDIR=CACHE.name,
        XDG_CACHE_HOME=CACHE.name,
        MPLCONFIGDIR=CACHE.name,
    )

    import numpy as np
    import scipy
    import torch
    from curves import NAMES, load
    from validate import validate

    print(__doc__)
    print(
        "Python",
        sys.version.split()[0],
        "NumPy",
        np.__version__,
        "SciPy",
        scipy.__version__,
        "Torch",
        torch.__version__,
        "g++",
        subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip(),
    )
    for file in ("models", "checkpoints"):
        print(file + ".npz SHA256", sha256(Path(f"data/{file}.npz").read_bytes()).hexdigest())
    for name in NAMES:
        print(
            name,
            "SHA256(Wi,Wh,Wo LE f64)",
            sha256(b"".join(a.astype("<f8").tobytes() for a in load(name))).hexdigest(),
        )
    stages = dict(
        checks=validate,
        exact=exact,
        primary=lambda: registered(732000),
        geometry=geometry,
        extra=extra,
        encoding=encoding,
        compare=compare,
        repeat=lambda: registered(733000),
    )
    for label in sys.argv[1:] or stages:
        print("\nSTAGE", label, flush=True)
        stages[label]()
        cpu, wall, peak = cost()
        print(
            f"Cumulative cost after {label} {cpu:.2f} CPU s, {wall:.2f} wall s, peak {peak} KiB", flush=True
        )
    CACHE.cleanup()
