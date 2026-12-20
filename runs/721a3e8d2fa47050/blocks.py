"""Retain finished groups if a process is interrupted. Replay always recomputes."""
from time import process_time
import sys
import numpy as np
from common import CACHE, load

def collect(label,count,one):
    tic = process_time()
    pieces = []
    for start in range(0,count,16):
        end = min(start+16,count)
        path = CACHE/f'{label}-{start}-{end}.npz'
        if '--resume' in sys.argv and path.exists():
            block = load(path)
        else:
            rows = [one(i) for i in range(start,end)]
            block = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
            if count > 16:
                tmp = path.with_suffix('.partial.npz')
                np.savez(tmp,**block)
                tmp.replace(path)
        pieces.append(block)
        print(label,end,'CPU',round(process_time()-tic,2))
    return {k:np.concatenate([z[k] for z in pieces]) for k in pieces[0]}
