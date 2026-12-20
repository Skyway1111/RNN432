"""Small gates on development starts and synthetic labels only."""
import numpy as np
from score import probabilities, wstats
from weights import arrays, trajectory
from paths import TMP, budget

w0, p, y, sim, n = arrays(False)
a = np.arange(n)%2==0
order = np.r_[np.where(a)[0], np.where(~a)[0]]
out = trajectory(w0[order], y[a], sim["U"][order])
assert out.shape == (12,6,2,432)
stats = {}
wstats(stats, "stub", out, [y[~a,:, :2], y[~a,:, :2]], True)
assert stats["sign-stub"].shape == (12,6,2)
z=np.zeros((2,6,8192),dtype=int)
probabilities(stats, "prior", [z,z+1], np.full(8192,2))
assert all(np.isfinite(v).all() for v in stats.values())
print("development array and scoring smoke check passes",budget())
