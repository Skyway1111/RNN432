"""Is lost fate a function of drift by 2,048 alone, whatever was changed at birth, or in the data?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from birth import N, aspects, draw, fate
from fast import pack, race

g = np.random.default_rng(5750000)
W = draw(g)
A = aspects(W, g)
first, second = np.load(sys.argv[1]), np.load(sys.argv[2])
assert (first["W"] == W).all() and list(A) == list(first["names"])
end = lambda w, s: race(pack(w), s, end=2048, keep=(2048,))[2][2048][:, 0]
base = [end(W, s) for s in (1, 3)]
alt = end(np.concatenate(list(A.values())), 2).reshape(len(A), N, 432)
gap = lambda x, y: np.median(np.linalg.norm(x - y, axis=1))
B = first["base"][..., 23:32].mean(-1)
share = lambda l: ((l - l.mean()) * (B.mean(0) - B.mean())).mean() / B.var(1).mean()
rows = [("different data only", gap(base[0], base[1]), share(fate(first["curves"][0])))]
# Distances to the intact copy on another stream, so every row carries the same data drift.
rows += [(n, gap(alt[k], base[0]), share(fate(first["curves"][k]))) for k, n in enumerate(A) if k]
rows += [(n, float(np.hypot(np.median(second["dist"][k][:, 3]), rows[0][1])), share(fate(second["curves"][k]))) for k, n in enumerate(second["names"]) if k]
rows.sort(key=lambda r: r[1])
print("drift by 2,048 from the intact start on other data (rows from round two add data drift in quadrature)")
for n, d, s in rows:
    print(f"{n:26s} drift {d:5.2f}  share of fate {s:+.3f}")
d, s = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
r = lambda v: np.argsort(np.argsort(v))
print(f"rank correlation of drift and share over {len(rows)} kinds of change: {np.corrcoef(r(d), r(s))[0, 1]:.2f}")
