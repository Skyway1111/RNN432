"""portable-state  f315c5dd60fec7fc  base 216e425e4713c26538668239e0f5a7ccf2530784
Run from checkout root with PYTHONPATH=. "$SCIENCE" runs/f315c5dd60fec7fc/run.py

REGISTERED  Primary M16,10 example, cut 6. Predict >0.5% conditional disagreement
(lower Wilson endpoint), >=88% roll agreement, no advantage over exact sorting.
One strict disagreement falsifies universal sufficiency. Other cuts and zoo seeds
are secondary. All previous findings are development data. The smoke check used
other Gaussian draws and the first 512 rows of redraw uniforms per arm. No
adjustments to the registered method or failed assertions.

RULE  M4,3 s0, selected by prior accuracy. For input weights w, A=Wh, B=Wo,
g=h/|w|, C=-diag(1/w) A diag(|w|), D=(B-B[0]) diag(|w|).
Update g'=[sign(w)*(x-Cg)]+. Scores relative to class 0 are Dg'.
At z=max(Cg), the negative hinges shut. The old-class contrast is approximately
67.7*((Cg)[0]-(Cg)[1]) by D[1]. Use its exact sign to pick the larger old item.
The normalization is exact. The larger-item heuristic and extension are hypotheses.
Store two (position,value) pairs P,Q. Initialize P by this comparator, Q the other.
Replay both in chronological order from zero with each new token. The median head
picks Q, the comparator picks P from the other two. Return the position of Q.

METRICS  Argmax identity, including wrong classes. True top-two sorting is the task
control. An affine OLS probe h_t -> (maximum, second) gets the same position tags.
Use either exact sorting or the same rolling head to finish each continuation.
Given top k and their positions, the remaining prefix slots are iid normals below
the kth value. Resample them, replace the full hidden state and keep suffixes identical.
For k=2 require both pair tags and values equal for the primary matched test.
Each member has the original marginal law. On a matched disagreement at least
one prediction using only that state and suffix must fail. Thus P(match AND flip)/2
lower-bounds unconditional error, without assuming the rolling decoder is optimal.

EXPLORATORY  Hamming-one search seed 610500, then exhaustive strict-order integer grid.
Rank witnesses were selected by mutating prefixes with many winner changes (seeds
610500..610506). Verification uses exact stored dyadics. Rounded displays only.
On a fixed route, a winning pair changes at z=r*u for prefix u. For infinity radius
e, the root moves <=e*||r||_1. Bound each gate, rank and competing-score change by
e*(||a_prefix||_1 + |a_z|*(1+||r||_1)) for its coefficient row a. certify.py keeps
this below its strict slack. Full row rank gives some different root for every two
distinct prefixes in the box. A shared z between those roots gives different answers
with the same input ranking. Fix later prefix coordinates to get the earlier cuts.
An exact state must be injective here. By invariance of domain its continuous part
needs at least t coordinates at cut t where discrete tags are locally constant
(padding fewer coordinates with zeros would yield an image with empty interior).
This concerns exact decisions on real inputs. The selected boxes can be small and
ill-conditioned. It gives no useful approximation threshold on its own. frequency.py
checks fresh Gaussian prefixes using integer arithmetic. Search misses are inconclusive.
nulls.py holds the probe fixed numerically. The sham uses a random discarded-input
direction of equal length. This test uses constrained edits.
"""
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


if __name__ == "__main__":
    print(__doc__, flush=True)
    here = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONPATH=".", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
               XDG_CACHE_HOME=str(here / ".cache"))
    start = time.monotonic()
    for part in ("certify", "measure", "frequency", "nulls", "recheck"):
        subprocess.run([sys.executable, str(here / f"{part}.py")], env=env, check=True)
        cost = resource.getrusage(resource.RUSAGE_CHILDREN)
        print(f"Through {part}: {cost.ru_utime+cost.ru_stime:.2f} CPU s, {time.monotonic()-start:.2f}"
              f" wall s, peak {cost.ru_maxrss} KiB", flush=True)
