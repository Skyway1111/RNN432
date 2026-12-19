"""Recover individual reference draws after an interrupted group."""
from time import process_time
import sys
import rate
import observe
from study import CACHE,sha,load,save

base=observe.truth

def cached(w,seed,n,rerate=False):
    tag='_'.join(map(str,[*seed,n,int(rerate),sha(w)]))
    path=CACHE/'completed'/f'{tag}.npz'
    path.parent.mkdir(exist_ok=True)
    if path.is_file():
        return load(path)['hits']
    hits=base(w,seed,n,rerate)
    save(path,hits=hits)
    if seed[-1]%8==7:print('saved',*seed,round(process_time(),2),flush=True)
    return hits

if __name__=='__main__':
    observe.truth=cached
    for g in map(int,sys.argv[3:]):
        (rate.rate if sys.argv[2]=='rate' else rate.repeat)(g,sys.argv[1]=='dev')
