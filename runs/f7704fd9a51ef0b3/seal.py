"""Hash all deterministic forecast material before either held ordinary learner runs."""
import hashlib
import sys
from pathlib import Path
import numpy as np
from paths import ROOT, TMP
from weights import METHODS


def digest(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def listing():
    files = ["test0.npy", "transfer.npy", "law-prior.npy", "w-init.npy", "w-mean.npy",
             "w-UF.npy", "w-UQ.npy", "adjust-K.npz", "adjust-L.npz"]
    for tag in METHODS:
        files.extend([f"test{tag}.npy", f"law-{tag}.npy", f"cal-{tag}.npz"])
        files.extend(f"test{tag}-{mode}.npy" for mode in ("acc", "role", "ag", "eval"))
        files.extend(f"w-{tag}{s}.npy" for s in ("", "s", "x", "r"))
    files.extend(f"dev{k}.npy" for k in "01FUCQ")
    code = ["paths.py", "design.py", "stride.cpp", "weights.py", "adjust.py", "adjust.cpp",
            "behavior.py", "primary.py", "score.py", "seal.py", "example.npz"]
    entries = [(ROOT / name, name) for name in code] + [(TMP / name, ".tmp/"+name) for name in files]
    return "".join(f"{digest(f)}  {name}\n" for f, name in sorted(entries))


if __name__ == "__main__":
    check = len(sys.argv)>1 and sys.argv[1] == "check"
    if not check:
        for k in (1, 2):
            assert not (TMP/f"test{k}.npy").exists()
    s = listing()
    p = ROOT/"seal.sha256"
    if check:
        assert s == p.read_text()
    else:
        p.write_text(s)
    print("sealed files", len(s.splitlines()), "manifest", digest(p))
