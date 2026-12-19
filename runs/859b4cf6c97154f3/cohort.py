"""Generate sealed cut forecasts, then intervention branches in restartable chunks."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
from time import process_time
import sys

import numpy as np

from design import COUNT, EARLY, REPEAT, forecasts, acquire
from model import HERE, CACHE

OUT=Path(os.environ.get("EVIDENCE",HERE))
OUT.mkdir(exist_ok=True)
CHUNKS=OUT/".cache"
CHUNKS.mkdir(exist_ok=True)


def data(key):
    with np.load(OUT/(key+".npz")) as z:
        return dict(z)


def digest(payload):
    h=sha256()
    for key,x in sorted(payload.items()):
        h.update(key.encode())
        h.update(str(x.dtype).encode())
        h.update(str(x.shape).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def write(path,payload):
    temp=path.with_suffix(".tmp.npz")
    np.savez(temp,**payload)
    temp.replace(path)


def read_frozen():
    f=data("cut")
    if digest(f)!=(OUT/"lock.txt").read_text().strip():
        raise ValueError("forecast lock mismatch")
    return f


def train(i,cuts):
    s=cuts["s"][i]
    j,e,_=cuts["which8192"][i]
    record={"main":acquire(s[1],j,i,"main")}
    if s[1,0,e]<0:
        record["neg"]=acquire(s[1],e,i,"neg")
        np.testing.assert_array_equal(record["main"]["w"][0],record["neg"]["w"][0])
        np.testing.assert_array_equal(record["main"]["release"][0],record["neg"]["release"][0])
    if i<EARLY:
        record["early"]=acquire(s[0],cuts["which4096"][i,0],i,"early")
    if i<REPEAT:
        record["repeat"]=acquire(s[1],j,i,"repeat")
    return {k+"_"+field:x for k,r in record.items() for field,x in r.items()}


def chunk(key,begin,n,force=False):
    if key=="cut":
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cuts=None
    else:
        cuts=read_frozen()
    def make(i):
        path=CHUNKS/f"{key}.{i}.npz"
        if force or not path.exists():
            row=forecasts(i) if key=="cut" else train(i,cuts)
            write(path,row)
        return i
    timer=process_time()
    with ThreadPoolExecutor(2) as pool:
        for i in pool.map(make,range(begin,min(begin+n,COUNT))):
            if (i+1)%8==0 or i==begin or i+1==begin+n:
                print(key,"through index",i,"cpu seconds",round(process_time()-timer,2))


def seal(key):
    parts={}
    for i in range(COUNT):
        with np.load(CHUNKS/f"{key}.{i}.npz") as row:
            for name,x in row.items():
                parts.setdefault(name,[]).append((i,x))
    if key=="cut":
        neg=[i for i,s in parts["s"] if s[1,0,parts["which8192"][i][1]]<0]
        payload={"neg":np.array(neg,dtype=int)}
        for name,values in parts.items():
            indices=[i for i,_ in values]
            selected=neg if name.endswith("E") else list(range(EARLY if name.endswith("4096") and not name.startswith("which") else COUNT))
            assert indices==selected
            payload[name]=np.stack([x for _,x in values])
        write(OUT/"cut.npz",payload)
        lock=digest(data("cut"))
        assert lock==digest(payload)
        (OUT/"lock.txt").write_text(lock+"\n")
        print("locked",COUNT,len(neg),"sha256",lock)
    else:
        cuts=read_frozen()
        for k,ids in [("main",np.arange(COUNT)),("neg",cuts["neg"]),("early",np.arange(EARLY)),("repeat",np.arange(REPEAT))]:
            payload={"ids":ids}
            for name,values in parts.items():
                lab,field=name.split("_",1)
                if lab!=k:
                    continue
                np.testing.assert_array_equal([i for i,_ in values],ids)
                payload[field]=np.stack([x for _,x in values])
            write(OUT/(k+".npz"),payload)
            h=digest(data(k))
            assert h==digest(payload)
            print(k,len(ids),h)


if __name__=="__main__":
    key=sys.argv[1]
    assert key in ("cut","train")
    if sys.argv[2]=="seal":
        seal(key)
    else:
        chunk(key,int(sys.argv[2]),int(sys.argv[3]),"force" in sys.argv)
