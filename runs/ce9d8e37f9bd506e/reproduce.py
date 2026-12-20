"""Replay the registered study and exploratory controls in a private temporary directory."""
import sys
from pathlib import Path

import numpy as np


def primary():
    from study import FINAL, batch
    from replay import forecast, replay
    for age in (0, FINAL):
        batch(age, 512, 5480100)
    for t in range(20, 30):
        batch(2**t, 64, 5482000)
    for age in (0, 2**24, 2**26, FINAL):
        batch(age, 256, 5486000, small=True)
    for small in (False, True):
        forecast(small)
        replay(small)


def secondary():
    import bridge, cuts, frontier, local, lotteries, phase, roles, scaling, transfer
    for stage in (bridge, cuts, frontier, local, phase, roles, scaling, transfer):
        print("Running", stage.__name__, flush=True)
        stage.acquire(False)
    lotteries.draw()


def compare(folder):
    src = Path(__file__).parent
    names = lambda d: sorted(f.name for f in d.glob("*.np[zy]"))
    assert names(src) == names(folder)
    for name in names(src):
        if name.endswith(".npy"):
            np.testing.assert_array_equal(np.load(src/name), np.load(folder/name))
        else:
            with np.load(src/name) as a, np.load(folder/name) as b:
                assert a.files == b.files
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
    print("All", len(names(src)), "saved result files exactly reproduced, including source forecasts.")


def report():
    import bridge, cuts, frontier, local, lotteries, phase, roles, scaling, score, transfer
    np.set_printoptions(linewidth=180)
    score.report()
    for stage in (frontier, bridge, local, scaling, phase, transfer, cuts, lotteries, roles):
        print("\nEXPLORATORY", stage.__name__)
        stage.score()


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "compare":
        compare(Path(sys.argv[2]))
    else:
        {"primary": primary, "secondary": secondary, "report": report}[stage]()
