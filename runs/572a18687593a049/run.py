"""Run from the project root with PYTHONPATH=. and the protocol science interpreter."""

import os
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic, process_time

import numpy as np
import scipy
import torch

import anchor
import audit
import challenge
import confidence
import dual
import fresh
import homogeneous
import optimal
import reversal
import study

start = monotonic()


def stamp(label):
    print(
        "cost through",
        label,
        "CPU s wall s max KiB",
        round(process_time(), 3),
        round(monotonic() - start, 3),
        getrusage(RUSAGE_SELF).ru_maxrss,
        flush=True,
    )


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert os.getenv("CUDA_VISIBLE_DEVICES") == ""
    assert os.getenv("OMP_NUM_THREADS") == "2" and os.getenv("OPENBLAS_NUM_THREADS") == "1"
    torch.set_num_threads(1)
    print("additive-certificate 572a18687593a049 base 8edbb3e2511ab94f8981055104cc2fee9cad9b1f")
    print("Python numpy scipy torch", sys.version.split()[0], np.__version__, scipy.__version__, torch.__version__)
    print("CPU, CUDA hidden, OMP2 OpenBLAS1 Torch1, up to two training workers. Nats. t counts optimizer updates.")
    print(
        "Archive s0..4 and earlier ledger are development. FP64 evaluation. First priority except strict indicated."
    )
    print("Setup seeds 872998/9 and smoke s0/1 excluded from prospective forecasts.")
    print(
        "Archive iid study skips preview 1024 calibration, 2048 test rows. Unskipped Torch is overlapping validation."
    )
    fast = sys.argv[1:] == ["--check"]
    assert not sys.argv[1:] or fast
    audit.arithmetic(not fast)
    audit.controls()
    for n in (3, 10):
        audit.coupling(n)
        audit.challenge_check(n)
        audit.envelope_check(n)
        small = dual.bracket(n, 256)
        assert float(small[0]) > (0.919 if n == 3 else 1.289) and small[1] - small[0] < 0.001
    stamp("preflight")
    if fast:
        optimal.check()
        anchor.smoke()
        return
    for n in (3, 10):
        print("archive M", 4 if n == 3 else 16, n)
        hom = homogeneous.certify(n)
        ce = dual.bracket(n, 16384)
        stamp("proofs")
        study.run(n, ce)
        audit.replay(n, float(hom[0]), float(ce[0]))
        confidence.run(n, [hom, ce[:2]])
        stamp("archive")
        challenge.run(n)
        reversal.run(n)
        if n == 3:
            reversal.finite(3, 65536, (False,))
            reversal.finite(3, 131072, (True,))
        else:
            reversal.finite(10)
        stamp("boundary")
    print("Fresh M16,10 ARC B1024 FP32 AdamW .001. Paired CPU seeds 913400..431, batches +1M, sampling +2M.")
    print("N true to 6144. H signed slopes soft, J categorical H, Q 16384-cell scalar lookup to 4096.")
    table = fresh.lookup(ce[2])
    fresh.smoke(table)
    stamp("training smoke")
    paths = fresh.launch(table, fresh.SEEDS)
    stamp("trained")
    scores = fresh.evaluate(paths)
    assert scores.shape == (len(fresh.SEEDS), len(list(fresh.cases())), 2, 10)
    assert np.isfinite(scores).all()
    fresh.report(scores, float(hom[0]), float(ce[0]))
    stamp("finished")
    optimal.check()
    anchor.run(paths)


if __name__ == "__main__":
    main()
