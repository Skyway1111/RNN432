"""Separate frozen shift/twoWrong (one label) from mistakes on each input."""
import numpy as np

from phase import run_net, unpack
from report import ROOT, bootstrap, ci, load


def audit():
    keys, tables = load(False)
    counts = dict(zip(keys, tables[16384].transpose(2, 0, 1, 3), strict=True))
    any_error = counts["map/rank/error"]
    both = counts["map/rank/both_wrong"]
    single_label = counts["shift/twoWrong"]
    panels = [np.random.default_rng(1870000+j).normal(size=(8192, 10)) for j in range(2)]
    with np.load(ROOT/"ordinary.npz") as weights:
        for i in range(80):
            w = unpack(weights[str(1860000+i)][2].astype(float))
            for j, x in enumerate(panels):
                old = run_net(w, x)
                correct = old == x.argsort(1)[:, -2]
                totals = np.zeros(3, dtype=int)
                for sign in (1, -1):
                    moved = x.copy()
                    moved[:, :7] = np.roll(x[:, :7], sign, axis=1)
                    new = run_net(w, moved)
                    label = moved.argsort(1)[:, -2]
                    miss = (new != old) & (new != label)
                    totals += [miss.sum(), (miss & ~correct).sum(), (miss & (old != label)).sum()]
                assert list(totals) == [any_error[i,j,1], both[i,j,1], single_label[i,j,0]]
    stats = {"both miss shifted label / changes": single_label,
             "each misses own label / changes": np.stack([both[:,:,1], single_label[:,:,1]], axis=2)}
    for arm in ("copy", "rank", "input", "rankSham", "rankOpposite"):
        wrong = counts[f"map/{arm}/both_wrong"]
        stats[arm + " old wrong"] = wrong
        stats[arm + " old right"] = counts[f"map/{arm}/error"] - wrong
    result = bootstrap(list(stats), np.stack(list(stats.values()), axis=2))
    print("Label audit at 16384, direct re-sort agrees on all 160 model-panel pairs.")
    print("Arm rows measure exact recall among changed mistakes, split by original correctness.")
    for key, values in stats.items():
        num, den = values.sum((0,1)).astype(int)
        print(key, f"{num}/{den}", ci(result[key]))


if __name__ == "__main__":
    audit()
