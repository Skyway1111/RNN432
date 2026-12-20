"""Hash forecast inputs, fitted advice, estimators, predictions and primary scoring."""
import hashlib
from pathlib import Path
import sys
from paths import ROOT,TMP

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def seal():
    sources = ("paths.py","variants.cpp","panels.py","fit.py","advice.npz","noise.py","noise.npz",
               "controls.cpp","controls.py","variance.cpp","variance.py","targets.py","normal.py",
               "normal.cpp","score.py","consensus.py","primary.py","forecast.py","replay.py","seal.py","example.npz")
    for name in sources:
        yield ROOT/name
    for name in ("learner.cpp","learner.py","native.py","zoo.py"):
        yield ROOT.parent.parent/"az"/name
    for tag in ("dev","test","choice","scores","role","what","law","query","base"):
        yield from sorted(q for q in TMP.glob(tag+"*.npy") if q.stem not in ("test1","test2","choice1","choice2","role1","role2"))


if __name__=="__main__":
    entries = list(seal())
    assert len(entries)==len(set(entries))
    text = "".join(f"{digest(q)}  {q.relative_to(ROOT.parent.parent)}\n" for q in entries)
    f = ROOT/"seal.sha256"
    if sys.argv[1]=="create":
        assert not (TMP/"test1.npy").exists() and not (TMP/"test2.npy").exists()
        assert not list(TMP.glob("partial*.npz"))
        f.write_text(text)
    else:
        assert text==f.read_text()
    print(len(entries),"hashes",digest(f))
