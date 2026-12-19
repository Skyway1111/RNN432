"""Freeze forecasts in seed order. Preserve raw scores, starting states and replay hashes."""
from hashlib import sha256
import sys

import numpy as np

from base import AT, CACHE, ROOT, START, digest, file, log, read, write

SEEDS = range(START, START+128)
STAGES = ("fork", "mask", "cut", "pred", "velocity", "trial", "repeat", "exchange", "exchange2", "dose", "echo", "exchangeScore", "echoScore", "doseScore", "match", "cross", "score")
ARCHIVE = ROOT/"evidence.npz"


def fingerprint(stage):
    return np.array([digest(read(stage, i)) for i in SEEDS])


def freeze(last):
    for stage in STAGES[:STAGES.index(last)+1]:
        ids = fingerprint(stage)
        path = CACHE/(stage+".npy")
        if path.exists():
            np.testing.assert_array_equal(np.load(path), ids)
        else:
            np.save(path, ids)
        if ARCHIVE.exists():
            with np.load(ARCHIVE) as d:
                np.testing.assert_array_equal(d["sha_"+stage], ids)
        print("SHA256", stage, len(ids), sha(ids))


def sha(ids):
    return sha256("".join(ids).encode()).hexdigest()


def compact(seed):
    data = {}
    for k in ("fork", "mask", "cut", "score"):
        data.update({k+"_"+name: value for name, value in read(k, seed).items()})
    p = read("pred", seed)
    for k, v in p.items():
        if k.startswith("pop_") or k.startswith("motion_"):
            continue
        data["pred_"+k] = v
    for a in ("Z", "W"):
        data["f4_"+a] = p["pop_"+a][AT[4]]
    trial = read("trial", seed)
    for a in ("Z", "W", "M", "V", "lW", "lM", "F"):
        data["w4_"+a] = trial[a][AT[4]]
    for a in ("Z", "W"):
        data["late_"+a] = trial[a][[AT[64], AT[256]]]
    extra = read("velocity", seed)
    for k in ("tau", "lag", "l", "expected", "origin", "fixed"):
        data["vel_"+k] = np.asarray(extra[k])
    data.update({"vel_"+k:v for k,v in read("exchangeScore", seed).items()})
    data["dose"] = read("doseScore", seed)["values"]
    data["match"] = read("match", seed)["values"]
    data["cross"] = read("cross", seed)["values"]
    data.update({"echo_"+k:v for k,v in read("echoScore", seed).items()})
    return data


def collect():
    out = {"seed": np.array(SEEDS)}
    out.update({"sha_"+k: np.load(CACHE/(k+".npy")) for k in STAGES})
    rows = [compact(seed) for seed in SEEDS]
    for key in rows[0]:
        out[key] = np.stack([row[key] for row in rows])
    log("raw contents", digest(out))
    if ARCHIVE.exists():
        with np.load(ARCHIVE) as saved:
            assert set(saved.files) == set(out)
            for key in out:
                np.testing.assert_array_equal(out[key], saved[key])
        log("saved independent archive matches")
    else:
        np.savez_compressed(ARCHIVE, **out)


def extract(stage):
    with np.load(ARCHIVE) as d:
        rows = {k[len(stage)+1:]: d[k] for k in d.files if k.startswith(stage+"_")}
        assert stage in ("fork", "cut", "mask")
        for i, seed in enumerate(SEEDS):
            row = {k: v[i] for k,v in rows.items()}
            if file(stage, seed).exists():
                assert digest(read(stage, seed)) == digest(row)
            else:
                write(stage, seed, **row)
        np.testing.assert_array_equal(fingerprint(stage), d["sha_"+stage])


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        for k in ("fork", "mask", "cut"):
            extract(k)
    else:
        freeze(sys.argv[1])
        if sys.argv[1] == "score":
            collect()
