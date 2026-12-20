"""Falsify a simple second-moment explanation using the very same surrogate rows."""
import sys
import time

import numpy as np
from az import learner
from az.native import F32, INT, kernel
from behavior import forward, panel
from design import batches, grid
from paths import BASE, BIN, IDX, ROOT, TMP, budget, sha
from weights import load


def advance(s, start, x, mode):
    f = kernel(ROOT/"adjust.cpp", "adjust", (F32, INT, INT, INT, F32),
               "-march=native", "-mprefer-vector-width=512", "-fno-math-errno", "-fno-strict-aliasing")
    f(s, start, len(x), mode, x)


def check():
    x = batches("Q", grid("Q", BIN*256), BIN)[0]
    ref = learner.initial(BASE+8000)
    z = ref.copy()
    learner.advance(ref, 0, x)
    advance(z, 0, x, 0)
    print("control 512 max diff", np.max(abs(ref-z), axis=1))
    np.testing.assert_array_equal(z, ref)
    z = learner.initial(BASE+8000)
    model = z.astype(float)
    for t in range(12):
        # Obtain g from an independent native one-step first moment with m=0.
        s = np.zeros_like(z)
        s[0] = z[0]
        learner.advance(s, t, x[t:t+1])
        g = s[1].astype(float)/.1
        m = .9*z[1].astype(float) + .1*g
        beta = .9**(t+1)
        c = np.sum((.1*.9**np.arange(t+1)/(1-beta))**2)
        q = max(0., (.25-c)/max(1e-12, 1-c))
        v = .999*z[2].astype(float) + .001*(q*g*g+(1-q)*(m/(1-beta))**2)
        advance(z, t, x[t:t+1], 1)
        np.testing.assert_allclose(z[2], v, atol=1e-12, rtol=2e-5)
    assert np.isfinite(z).all()
    print("first 12 adjusted moment updates validated", budget())


def generate():
    starts = load("test", 0)
    x = panel("eval")
    seq = batches("Q", grid("Q", 4096*256), 4096)
    for mode, tag in ((1, "K"), (2, "L")):
        t = time.process_time()
        state = np.zeros((len(starts), 3, 3, 432), np.float32)
        choice = np.zeros((len(starts), 3, len(x)), np.int8)
        for i, w0 in enumerate(starts):
            s = np.zeros((3, 432), np.float32)
            s[0] = w0
            for j, b in enumerate(seq):
                advance(s, j*BIN, b, mode)
                if j in IDX:
                    k = list(IDX).index(j)
                    state[i, k] = s
                    choice[i, k] = forward(s[0], x).argmax(1)
        assert np.isfinite(state).all()
        np.savez(TMP/f"adjust-{tag}.npz", state=state, choice=choice)
        print(tag, sha(state), sha(choice), "CPU", time.process_time()-t, budget())


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else generate()
