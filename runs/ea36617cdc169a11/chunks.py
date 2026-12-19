"""Restart a group without changing a seed or using a partial outcome."""
import sys
from pathlib import Path
import numpy as np

from train import TMP
from records import load, save, digest


def collect(key, seeds, run):
    path=TMP / key
    path.mkdir(exist_ok=True)
    paths=[]
    for i in range(0,len(seeds),8):
        cut=slice(i,min(i+8,len(seeds)))
        f=path/f"{i:03d}.npz"
        if (f.exists() and "--resume" in sys.argv):
            with np.load(f) as d:
                z=dict(d)
        else:
            z=run(cut)
            assert all(np.isfinite(x).all() for x in z.values())
            np.savez(f,**z)
        np.testing.assert_array_equal(z["seed"],seeds[cut])
        print(key,i,digest(z)[:16],flush=True)
        paths.append(z)
    save(key,**{k:np.concatenate([p[k] for p in paths]) for k in paths[0]})


if __name__=="__main__":
    from train import train
    key=sys.argv[1]
    d=load(key+"p")
    age=int(key.lstrip("symreal"))
    def one(cut):
        seed=d["seed"][cut]
        path,u=train(seed,d["init"][cut],age,age+d["horizons"],d["cfg"],10*age+int(key.startswith("sym")))
        return dict(seed=seed,w=path[:,:,:,0],info=u)
    collect(key,d["seed"],one)
