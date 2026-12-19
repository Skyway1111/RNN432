"""Second stream plus a randomized, common column scale using the transfer operator."""
import sys
import time
from study import *


def scale(seed):
    return 2**(-2-10*np.random.default_rng(int(seed)+5100000).random())


def events(path,p,k):
    """Every true support change. Missing time is END+1, initial state is time CUT."""
    j=1-k
    a,b=path[:,:2].T
    lo,hi=path[:,6:8],path[:,8:]
    signs=(hi>lo).astype(int)-(hi<lo)
    opposite=(a>0)&(b<0)|(a<0)&(b>0)
    mixed=signs[:,0]*signs[:,1]<0
    both=mixed&opposite
    unusual=mixed&~opposite
    both[unusual]=sides(path[unusual])==0
    phase=((path[:,j]*p<0),(signs[:,j]*p>0),both)
    first=[int(np.argmax(h)) if h.any() else len(h) for h in phase]
    lasting=[len(h)-int(np.argmax(~h[::-1])) if not h.all() else 0 for h in phase]
    times=np.array(first+lasting)+CUT
    times=np.r_[times,np.count_nonzero(~both[:-1]&both[1:]),int(both[-1] and opposite[-1]),
                int(np.sum(unusual)),int(np.sum(both&~opposite))]
    valid=np.minimum(first,len(path)-1)
    snapshots=path[valid]
    assert (sectors(path[-1])==0)==both[-1]
    assert first[2]==len(path) or sectors(snapshots[2])==0
    return times,snapshots


def repeat(row,check=False):
    a=int(row["arm"])
    factor=scale(row["seed"])
    duo=row["duo"].copy()
    duo[1-a,2,6:]=factor*duo[a,2,6:]
    path,final,q,stats=run(dict(row,duo=duo),ALT+["Pj","Pk"],alternate=True,audit=True)
    extra=final[-2:]
    np.testing.assert_array_equal(path[-1],final[:,0])
    raw=dict(seed=row["seed"],final=final[:-2],stats=stats[:-2],probes=path[PROBES[:-1]-CUT-1,:-2])
    timing=[]
    for name in CORE:
        trajectory=np.concatenate([duo[a,0,None],path[:,ALT.index(name)]])
        timing.append(events(trajectory,row["p"],row["k"]))
        if check:
            full=sides(trajectory)==0
            at=np.flatnonzero(full)
            after=np.flatnonzero(~full)
            assert timing[-1][0][2]==(at[0]+CUT if len(at) else END+1)
            assert timing[-1][0][5]==(after[-1]+CUT+1 if len(after) else CUT)
            assert timing[-1][0][6]==np.sum(~full[:-1]&full[1:])
    if check:
        ref=run(row,ALT,alternate=True)
        for key,value in raw.items():
            np.testing.assert_array_equal(ref[key],value)
        rng=suffix_rng(row,True)
        state=np.tile(row["duo"][a],(2,1,1))
        for h,k in enumerate([1-row["k"],row["k"]]):
            state[h,2,6+k::2]*=factor
        out=np.empty((CHUNK,2,10))
        release=np.zeros((2,2),np.int32)
        for t in range(CUT,END,CHUNK):
            tiny._kernel()(t,CHUNK,2,rng.standard_normal((CHUNK,2,BATCH)),state,out,release)
        np.testing.assert_array_equal(state,extra)
    return dict(**raw,scale=factor,random=extra[:,0],events=np.stack([x for x,w in timing]),
                at_event=np.stack([w for x,w in timing]))


def collect_alternate(root,start,stop):
    build()
    z=dict(np.load(root/"panel.npz"))
    assert start%16==stop%16==0 and stop<=len(z["seed"])
    for left in range(start,stop,16):
        path=root/f"alt-{left:04}.npz"
        if path.exists():
            raise FileExistsError(path)
        tic=time.process_time()
        result=stack(list(paired(lambda i:repeat(parts(z,i)),range(left,left+16))))
        np.savez(path,**result)
        print(path.name,digest(*result.values()),"cpu",round(time.process_time()-tic,3),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="dev":
        from check import DEV
        for seed in DEV[:2]:
            start=tiny.initial(seed)
            weak=design(start[None])[0][0]
            repeat(prefix(seed,start,weak),True)
            print("alternate exact, including random stock check",seed,scale(seed))
    else:
        collect_alternate(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
