"""Equal-time controls using the native code timed in the CPU audit."""

import ctypes
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

from az import evidence, native
from az.estimators import flow, lattice


def artifact(file):
    return evidence.blob("arc-cost", file)


@cache
def solver():
    direct = evidence.blob("strong-sampling", "direct.cpp").split(b'extern "C" int speed')[0]
    race = artifact("race.cpp")
    start = race.index(b"static inline void pair_fast")
    stop = race.index(b"static double joint(")
    # Keep the measured fused classifier and the same rank labels after casting to float.
    wrapper = b"""
extern "C" int score(int mode, const double *w, float *grid, int n, uint64_t *state) {
    if(mode==64) return bench<double,8>(w,nullptr,n,state);
    alignas(64) float u[432];
    for(int i=0;i<432;i++) u[i]=w[i];
    return int(baseline<8>(mode,u,grid,n,state));
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "clocked.cpp"
        p.write_bytes(direct + b"\n" + race[start:stop] + wrapper)
        return native.kernel(
            p,
            "score",
            (native.INT, native.F64, native.F32, native.INT, ctypes.c_void_p),
            *flow.FLAGS,
            "-Wno-ignored-attributes",
            "-lmvec",
            result=native.INT,
        )


@cache
def clock_grid(cap):
    m = (cap - 272) // 2488
    x, label = (
        lattice.latin_inputs(m // 90) if m < 720 else lattice.inputs(*lattice.strata(cap - 272, 2488))
    )
    n = len(x)
    f = np.zeros((11, ((n + 15) // 16) * 16), np.float32)
    f[:10, :n] = x.numpy().T
    f[10, :n] = label.numpy()
    f[10, n:] = -1
    return f, n, 272 + n * 120 + f.shape[1] * 2368


def clocked_lattice(w, cap):
    g, n, paid = clock_grid(int(cap))
    hit = np.array([solver()(0, t, g, g.shape[1], None) for t in w])
    return np.column_stack([hit / n, np.full(len(w), paid), np.full(len(w), n), np.full(len(w), n)])


if __name__ == "__main__":
    import sys

    from az import panel
    from az.estimators import rivals

    w = panel.terminals()[:3]
    for c in [*rivals.CAPS, 2 * rivals.CAPS[-1]]:
        g, n, paid = clock_grid(int(c))
        v = clocked_lattice(w, c)
        if len(sys.argv) > 1:
            sys.path.insert(0, sys.argv[1])
            from cases import Job, regular

            grid, m, q = regular(c, 2488)
            np.testing.assert_array_equal(grid, g)
            assert m == n and paid - q == 2368 * (g.shape[1] - n)
            job = Job("lattice", 0, grid, g.shape[1])
            hit = [job.run(t, np.ones(32, np.uint64))[3] for t in w]
            np.testing.assert_array_equal(v[:, 0], np.array(hit) / n)
        print(c, n, paid, v[:, 0], flush=True)
