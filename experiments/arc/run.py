"""Write cohort forecasts before calculating any reference hit counts."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from az import panel

from .cohorts import FIXED_SEED, GROUPS, grid_key, perturb, shards, weights
from .forecast import CAPS, COLUMNS, MATCH, METHODS, compute
from .reference import reference
from .sampling import counts as row_counts
from .sampling import paths


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prediction(w, uid, checks=False):
    value, cost, matched = compute(w, FIXED_SEED, grid_key(uid), uid, checks=checks)
    return {
        "value": value,
        "matched": matched,
        "cost": cost[:, 0],
        "direct": paths(w, uid, verify=checks),
    }


def provenance(w):
    return sha256(w.tobytes()).hexdigest()


def path(root, stage, tag):
    return root / f"{stage}-{tag}.npz"


def seal(root, stage):
    return "".join(f"{digest(f)}  {f.name}\n" for tag, *_ in shards() for f in [path(root, stage, tag)])


def check(root, stage):
    if (root / f"{stage}.sha256").read_text() != seal(root, stage):
        raise ValueError("missing or inconsistent forecast files")


def collect(root, stage, tag, name, indices):
    dest = path(root, stage, tag)
    if dest.exists():
        raise FileExistsError(dest)
    start = monotonic()
    units = []
    hashes = []
    data = []
    for i in indices:
        uid, w = weights(name, i)
        units.append(uid)
        hashes.append(provenance(w))
        if stage == "forecast":
            data.append(prediction(w, uid))
        else:
            counts = reference(w, uid, GROUPS[name].draws, verify=i == indices.start)
            data.append({"counts": counts})
    values = {k: np.stack([x[k] for x in data]) for k in data[0]}
    if stage == "reference":
        with np.load(path(root, "forecast", tag)) as z:
            np.testing.assert_array_equal(units, z["uid"])
            np.testing.assert_array_equal(hashes, z["hashes"])
    else:
        values.update(caps=CAPS, methods=METHODS, columns=COLUMNS, rows=row_counts(), pairs=MATCH)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.savez_compressed(f, uid=units, hashes=hashes, **values)
    tmp.rename(dest)
    print(dest.name, digest(dest), round(monotonic() - start, 1), "seconds", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("smoke", "list", "forecast", "reference", "seal"))
    p.add_argument("root", type=Path, nargs="?", default=Path("."))
    p.add_argument("parts", nargs="*")
    a = p.parse_args()
    if a.stage == "smoke":
        # Use ids outside the prospective set, and familiar development weights only.
        w = perturb(panel.terminals()[0], 3000, 1)
        v = prediction(w, 3000, checks=True)
        print(v["value"].shape, reference(w, 3000, 2**14, verify=True).shape)
    elif a.stage == "list":
        print(*(t for t, *_ in shards()))
    elif a.stage == "seal":
        if a.parts not in (["forecast"], ["reference"]):
            p.error("supply one stage to seal")
        s = a.parts[0]
        lines = seal(a.root, s)
        with (a.root / f"{s}.sha256").open("x") as f:
            f.write(lines)
    else:
        if not a.parts or not set(a.parts) <= {t for t, *_ in shards()}:
            p.error("supply known shard names")
        if a.stage == "reference":
            check(a.root, "forecast")
        a.root.mkdir(exist_ok=True, parents=True)
        for tag, k, subset in shards():
            if tag in a.parts:
                collect(a.root, a.stage, tag, k, subset)


if __name__ == "__main__":
    main()
