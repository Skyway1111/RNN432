"""Stop at first post-landmark negative input. No post-entry updates for selected starts."""
import sys
import time
from base import *

UNSELECTED=1536
END=2217920

def prefilter(starts):
    from az.tiny import forecast
    w=forecast(starts,correction='radial')
    j=np.argmin(abs(w[:,:2]),axis=1)
    i=np.arange(len(j))
    p=np.sign(w[i,1-j])
    a=p*w[i,j]
    d=p*(w[i,8+j]-w[i,6+j])
    return (a>-.10)&(a<.80)&(d<.10)

def entry(job):
    seed,flat,is_u=job
    j,p,s=oriented(native(from_flat(flat),0,START,rng(seed,0)))
    aligned=s[0,A]>0 and s[0,D]<0 and s[0,E]<0
    t,stop,z=START,0,s.copy()
    previous=np.zeros(2,dtype=bool)
    if aligned:
        gen=rng(seed,1)
        while t<WARM:
            n=min(512,WARM-t)
            paths=native(z,t,t+n,gen,True)
            h=first(paths[:,0,A]<0)
            previous|=(paths[:h,0,[L,D]]>np.array([1.,0.])).any(0)
            if h<=n:
                t+=h
                z=paths[h].copy()
                stop=1
                break
            z=paths[-1].copy()
            t+=n
    take=bool(stop and z[0,L]<1 and z[0,D]<0 and z[0,E]<0 and z[0,B]>0)
    return dict(seed=seed,u=is_u,start=flat,j=j,p=p,base=s,aligned=aligned,t=t,stop=stop,
                previous=previous,take=take,z=z)

def screen(lo,hi,nblind):
    from az.tiny import initial
    import torch
    torch.set_num_threads(1)
    rows=[]
    cpu=time.process_time()
    for begin in range(lo,hi,128):
        seeds=np.arange(begin,min(begin+128,hi))
        s=np.array([initial(int(seed)) for seed in seeds])
        u=seeds<nblind
        keep=u|prefilter(s)
        rows.extend(parallel(entry,zip(seeds[keep],s[keep],u[keep])))
        print('through',seeds[-1],'prefix trained',len(rows),'cut',sum(x['take'] for x in rows),
              'CPU',round(time.process_time()-cpu,3),flush=True)
    return stack(rows)

if __name__=='__main__':
    dev='dev' in sys.argv
    lo,hi=map(int,sys.argv[1:3])
    if dev:
        assert DEV<=lo<hi<=2220000
        limit=DEV+32
    else:
        assert LOW<=lo<hi<=END
        limit=LOW+UNSELECTED
    z=screen(lo,hi,limit)
    save(CACHE/f'screen{lo}.npz',z)
