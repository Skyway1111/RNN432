"""Change the continuation after 8,192 steps. Fix choices before generating new training batches."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from az.learner import advance

from .measure import hit, measure
from .report import CENSOR, bands
from .train import CHUNK, END, LESSON, POLICIES, ROOT, STEP, elapsed, save

CUT = LESSON // STEP
KEY = 5697000
PANEL = Path(__file__).resolve().parents[2] / "results/experiments/lessons/panel.npz"


def selectors(panel):
    values = panel["acc"][:, 0].mean(-2)
    t = hit(values)
    reached = np.where(t < CENSOR, t, -1)
    if np.any(reached.max(axis=1) < 0):
        raise ValueError("no successful policy for at least one start")
    release = values[..., CUT - 1]
    return {
        "first": t.argmin(1),
        "last": reached.argmax(1),
        "best": release.argmax(1),
        "worst": release.argmin(1),
        "including_misses": t.argmax(1),
    }


def continue_training(i, original, *, verify=False):
    # Share each batch across both starts and every schedule.
    state = original[:, :, CUT - 1].copy()
    path = np.empty_like(original)
    path[:, :, :CUT] = original[:, :, :CUT]
    g = np.random.default_rng((ROOT + 3000 if verify else KEY) + i)
    for t in range(LESSON, END, CHUNK):
        x = g.standard_normal((CHUNK, 10, 1024), dtype="f")
        for row in state.reshape(-1, 3, 432):
            advance(row, t, x)
        if (t + CHUNK) % STEP == 0:
            path[:, :, t // STEP] = state
            if verify:
                np.testing.assert_array_equal(state, original[:, :, t // STEP])
    return path


def collect(i, raw, out, verify):
    f = out / f"continue-{i}.npz"
    if not verify and (f.exists() or f.with_suffix(".part").exists()):
        raise FileExistsError(f)
    with np.load(raw / f"train-{i}.npz") as z:
        assert i == z["index"]
        np.testing.assert_array_equal(z["rules"], POLICIES)
        original = z["states"]
    if not verify:
        with np.load(out / "choices.npz") as p:
            j = list(p["index"]).index(i)
            assert sha256(original).hexdigest() == p["hashes"][j]
    start = elapsed()
    path = continue_training(i, original, verify=verify)
    runtime = elapsed() - start
    if verify:
        with np.load(raw / f"score-{i}.npz") as z:
            np.testing.assert_array_equal(measure(i, path[:, :, :, 0])["acc"], z["acc"])
    else:
        scores = measure(i, path[:, :, :, 0], keys=(KEY + 100, KEY + 200))
        save(
            f,
            index=i,
            acc=scores["acc"],
            runtime=runtime,
            hash=sha256(path).hexdigest(),
        )
    print(i, "CPU and elapsed", runtime, flush=True)


def collate(out):
    with np.load(out / "choices.npz") as p:
        choices = dict(p)
    with np.load(PANEL) as panel:
        np.testing.assert_array_equal(choices["index"], panel["index"])
        for key, m in selectors(panel).items():
            np.testing.assert_array_equal(choices[key], m)
    rows = []
    for i in choices["index"]:
        with np.load(out / f"continue-{i}.npz") as z:
            assert z["index"] == i
            rows.append(dict(z))
    return dict(
        **choices,
        **{k: np.stack([r[k] for r in rows]) for k in ("hash", "acc", "runtime")},
    )


def report(z):
    val = z["acc"]
    assert val.shape == (32, 10, 2, 2, 48) and np.all((0 <= val) & (val <= 1))
    t = hit(val.mean(-2))

    def choice(x):
        return np.take_along_axis(t, x[:, None], axis=1)[:, 0]

    times = {k: t[:, j] for j, k in enumerate(POLICIES)}
    for tag in ("first", "last", "best", "worst", "including_misses"):
        times[tag] = choice(z[tag])
        times["swap_" + tag] = choice(z[tag][:, ::-1])
    print("Rule / restricted mean / missed by horizon")
    for tag, x in times.items():
        print(tag, x.mean(), np.sum(x == CENSOR))
    pairs = [
        ("swap_first", "first"),
        ("last", "swap_last"),
        ("other", "first"),
        ("last", "-easy"),
        ("worst", "best"),
        ("last", "first"),
        ("swap_best", "best"),
        ("worst", "swap_worst"),
    ]
    x = np.stack([(times[a] - times[b]).mean(1) for a, b in pairs], 1)
    print("Difference in updates / simultaneous 95% interval")
    for (a, b), row in zip(pairs, bands(x, KEY + 300), strict=True):
        print(a, "minus", b, *row.round(3))
    print("Unseen result for 5620032", *t[0, :, 0])
    print(
        "Total suffix training and draw CPU seconds", round(z["runtime"][:, 0].sum(), 3)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("seal", "run", "check", "collect", "report"))
    p.add_argument("path", type=Path)
    p.add_argument("indices", nargs="*", type=int)
    p.add_argument("--raw", type=Path)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    if a.action == "seal":
        with np.load(PANEL) as z:
            np.testing.assert_array_equal(z["rules"], POLICIES)
            save(
                a.path / "choices.npz",
                index=z["index"],
                hashes=z["hashes"][:, 1],
                **selectors(z),
            )
    elif a.action in ("check", "run"):
        if not a.indices or a.raw is None:
            p.error("supply data indices and --raw")
        for i in a.indices:
            collect(i, a.raw, a.path, a.action == "check")
    elif a.action == "collect":
        z = collate(a.path)
        if a.save:
            save(a.save, **z)
        report(z)
    else:
        with np.load(a.path) as z:
            report(z)


if __name__ == "__main__":
    main()
