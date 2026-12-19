"""Fresh-process, already built. Keep process startup, loading W and construction separate."""

import sys
from time import perf_counter_ns as now

a = now()
import numpy as np
import panels

b = now()
w = panels.bases()[0]
v = panels.unpack(w)
c = now()
B = int(sys.argv[2])
if sys.argv[1] == "flow":
    import flow

    d = now()
    f = flow.geometry(flow.multiplicity(B))
    e = now()
    y = flow.estimate(v, B)
    h = now()
    check = flow.estimate(v, B)
    i = now()
    assert y == check
else:
    d = e = now()
    x = 16 * ((B // 2880 + 15) // 16)
    y = panels.sample(w, x, seed=panels.DEV + 9000)
    h = now()
    check = panels.sample(w, x, seed=panels.DEV + 9000)
    i = now()
    assert y == check
print(
    sys.argv[1],
    B,
    "us imports,weights,solver import,setup,first,repeat",
    np.round(np.diff([a, b, c, d, e, h, i]) / 1000, 1),
)
