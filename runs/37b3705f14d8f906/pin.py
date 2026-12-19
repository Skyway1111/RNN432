"""Check saved arrays against acquisition records, including the pre-intervention locks."""
import re
from base import WORK, digest, read
from run import N, STAGES


def verify():
    saved,locks = {},{}
    for f in sorted(WORK.glob("*.out")):
        if not f.stem[0].isdigit():
            continue
        for line in f.read_text().splitlines():
            m = re.fullmatch(r"(saved|locked) (\w+) (\d+) ([0-9a-f]{64})( [0-9.]+)?",line)
            if not m:
                continue
            kind,stage,j,value,_ = m.groups()
            key = stage,int(j)
            store = saved if kind=="saved" else locks
            if store.setdefault(key,value)!=value:
                raise AssertionError((f,key))
    count = 0
    from hashlib import sha256
    stages = [k for keys in STAGES.values() for k in keys]+["matchnorm","balanced","repeat","terminal","crossPred","crossObs"]
    for k in stages:
        n = 48 if k=="terminal" else N
        h = sha256()
        for i in range(n):
            actual = digest(read(k,i))
            if actual!=saved[k,i]:
                raise AssertionError((k,i,actual))
            h.update(actual.encode())
            count += 1
        if (k,n) in locks:
            assert h.hexdigest()==locks[k,n]
        elif k in ("start","prior","routes","matched2_","matched3_","fit","matchnorm","crossPred"):
            raise AssertionError(("missing lock",k))
        print("confirmed",k,n,h.hexdigest())
    print("all",count,"per-start hashes confirmed")


if __name__=="__main__":
    verify()
