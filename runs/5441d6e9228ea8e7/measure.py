"""Pinned single-query clocks. No target model outside the six development bases."""
import os
import platform
import resource
import sys
import time
from time import perf_counter_ns as clock, thread_time_ns as cpu

import numpy as np
from controls import timed_weights, load_ticks, pin, iid, bank, Original
from fast import I,P,fn,DIR,CACHE,CAPS,h,pack,run,all_points
from study import MATCH, shifted, digest

KINDS=('fresh','bank','sorted')
METHODS=('H','P','P-time','lattice','H64','early','late','prefix','layers','erfc')
BUILD=('H-grid','H-pack','H-native','H-wall','P-grid','P-pack','P-native','P-wall',
       'Pt-grid','Pt-pack','Pt-native','Pt-wall','lattice','H-load','P-load','Pt-load','lattice-load')
with np.load(DIR/'calibration.npz') as z:
    TILES,SIZES=z['tiles'],z['sizes']


def tile(n,col):
    return int(TILES[np.argmin(abs(np.log(n/SIZES))),col])


def ceil16(x):
    return (16*np.ceil(np.asarray(x)/16)).astype(int)


def curve(t):
    return np.maximum.accumulate(t,axis=-1)


def invert(target,t,sizes):
    """Linearly interpolate monotone time curves. Proportional extrapolations are flagged."""
    t=curve(t)
    i=(t<np.asarray(target)[...,None]).sum(-1)
    j=np.clip(i,1,len(sizes)-1)
    lo=np.take_along_axis(t,(j-1)[...,None],-1)[...,0]
    hi=np.take_along_axis(t,j[...,None],-1)[...,0]
    x=sizes[j-1]+(target-lo)*(sizes[j]-sizes[j-1])/np.maximum(hi-lo,1e-12)
    return np.where(i==0,target*sizes[0]/t[...,0],np.where(i==len(sizes),target*sizes[-1]/t[...,-1],x))


def med(t):
    return np.median(np.median(t,axis=1),axis=0)


def build(j,seed,w,raw):
    t=clock()
    a,b=h.layout(CAPS[j],seed)
    t1=clock()
    e,l=pack(a),pack(b)
    t2=clock()
    ns=run(w,e,l)[0]
    t3=clock()
    samples=[t1-t,t2-t1,ns,t3-t]
    for cap in (CAPS[j],MATCH[j]):
        t=clock()
        p=all_points(cap,seed)
        t1=clock()
        table=pack(p)
        t2=clock()
        ns=run(w,table)[0]
        t3=clock()
        samples.extend((t1-t,t2-t1,ns,t3-t))
    t=clock()
    grid=shifted(j,seed)
    samples.append(clock()-t)
    for path in raw:
        t=clock()
        read=np.fromfile(path,dtype='f')
        samples.append(clock()-t)
        del read
    return samples


def measured(fn):
    t=cpu()
    wall=clock()
    ns=fn()
    return ns,clock()-wall,cpu()-t


def direct_jobs(w,n,state,pair):
    x,y=pair
    return (lambda:iid(5,w,n,state,tile=tile(n,0))[0],
            lambda:iid(0,w,n,state,x,tile(n,1))[0],
            lambda:iid(6,w,n,state,y,tile(n,2))[0])


def method_jobs(w,plan,state):
    e,l,p,pt,lat,orig,erfc=plan
    er=np.empty((2,4))
    return (lambda:run(w,e,l)[0],lambda:run(w,p)[0],lambda:run(w,pt)[0],
            lambda:iid(0,w,lat.shape[1],state,lat,tile(lat.shape[1],1))[0],
            lambda:orig(w)[0],lambda:run(w,e)[0],lambda:run(w,None,l)[0],
            lambda:run(w,None,l,stage=1)[0],lambda:run(w,None,l,stage=2)[0],
            lambda:erfc(w.ctypes.data,e.ctypes.data,l.ctypes.data,er.ctypes.data,None,None,0))


def quote(times,sizes):
    return np.array([[invert(target,times[len(METHODS):].reshape(-1,3)[:,k],sizes)
                      for k in range(3)] for target in times[:4]])


def rerate(ws,g,state,plan,grants,reps):
    sets=[]
    for nrow in grants:
        sets.append([None,bank(ws[0],nrow[1],state)[0],bank(ws[0],nrow[2],state)[1]])
    t=np.empty((len(ws),reps,len(grants),4))
    for block in range(reps):
        for i in g.permutation(len(ws)):
            w=ws[i]
            primary=method_jobs(w,plan,state)
            for a in g.permutation(len(grants)):
                ns=grants[a]
                x,y=sets[a][1:]
                tasks=[primary[a],lambda:iid(5,w,ns[0],state,tile=tile(ns[0],0))[0],
                       lambda:iid(0,w,ns[1],state,x,tile(ns[1],1))[0],
                       lambda:iid(6,w,ns[2],state,y,tile(ns[2],2))[0]]
                for r in g.permutation(4):
                    t[i,block,a,r]=tasks[r]()
    return t


def acquire(j,phase,core,quick):
    cap=CAPS[j]
    g=np.random.default_rng([5464100+phase,j])
    state=g.bit_generator.random_raw(32)
    seed=5462000
    ws=timed_weights()[:3 if quick else 18]
    reps=1 if quick else (7 if phase==0 else 5)
    orig=Original(*h.layout(cap,seed))
    e,l=map(pack,orig.plan)
    p=pack(all_points(cap,seed))
    pt=pack(all_points(MATCH[j],seed))
    lat=shifted(j,seed)
    erfc=fn('erfc','query',P,P,P,P,P,P,I)
    plan=e,l,p,pt,lat,orig,erfc
    files=[CACHE/f'raw{k}.bin' for k in range(4)]
    buffers=(np.concatenate([e,l]),p,pt,lat)
    for path,ar in zip(files,buffers):
        ar.tofile(path)
        np.testing.assert_array_equal(np.fromfile(path,'f').view('u4'),ar.ravel().view('u4'))
    levels=[.375,.625,.875,1.125,1.5,1.9,2.25,2.625,3.,3.5,4,4.75,5.75,7.,9.,13.,19.,26.]
    if j<2: levels.extend([38.,56.])
    if j==0: levels.append(80.)
    if quick: levels=[.25,1.,2.,3.,4.,6.,9.]
    sizes=ceil16(np.array(levels)*cap/2880)
    banks=[]
    setup=np.zeros((len(sizes),1 if quick else 5,2))
    for a,n in enumerate(sizes):
        for r in range(setup.shape[1]):
            x,y,gen,sort=bank(ws[0],n,state)
            setup[a,r]=gen,sort
        banks.append((x,y))
    setup_grid=[]
    for r in range(2 if quick else 13):
        setup_grid.append(build(j,5464200+100*phase+20*j+r,ws[r%len(ws)],files))
    def jobs(w):
        base=list(method_jobs(w,plan,state))
        for n,pair in zip(sizes,banks):
            base.extend(direct_jobs(w,n,state,pair))
        return base
    for f in jobs(ws[0]): f()
    nmethods=len(METHODS)+3*len(sizes)
    t=np.empty((len(ws),reps,nmethods,3))
    order=np.empty((reps,len(ws),nmethods+1),np.int32)
    for r in range(reps):
        for b,i in enumerate(g.permutation(len(ws))):
            order[r,b,0]=i
            tasks=jobs(ws[i])
            order[r,b,1:]=g.permutation(len(tasks))
            for k in order[r,b,1:]:
                t[i,r,k]=measured(tasks[k])
    assert np.all(t>0) and os.sched_getaffinity(0)=={core}
    times=med(t[...,0])
    counts=quote(times,sizes)
    if not quick:
        assert counts.min()>=sizes[0] and counts.max()<=sizes[-1],(counts,sizes)
    grant=ceil16(counts)
    match=rerate(ws,g,state,plan,grant,1 if quick else 3)
    print("native cap",cap,"core",core,"methods",METHODS,"median us",np.round(times[:len(METHODS)]/1e3,3))
    print("sizes",sizes,"warm granted rows H/P/P-time/lattice by fresh/plain/ordered",grant)
    print("remeasured iid / target at grant",np.round(med(match)[:,1:]/med(match)[:,:1],3))
    print("setup us",np.round(np.median(setup_grid,axis=0)/1e3,3),"rss KiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          "CPU s",round(time.process_time(),2),flush=True)
    if not quick:
        np.savez_compressed(DIR/f'clock{phase}_{j}.npz',t=t,sizes=sizes,core=core,weights=digest(ws),
                            setup=setup,build=setup_grid,grant=grant,match=match,order=order,
                            lengths=np.array([v.nbytes for v in buffers]),methods=METHODS,components=BUILD)


if __name__=='__main__':
    before=load_ticks()
    quick='quick' in sys.argv
    phase=int('repeat' in sys.argv)
    avoid=-1 if not phase else int(np.load(DIR/'clock0_0.npz')['core'])
    print('machine',platform.uname(),'cpu',platform.machine(),
          'phase',phase)
    for a in range(64): h.layout(CAPS[2],5464300+phase*100+a)
    core=pin(before,avoid)
    for j in ([0,3] if quick else np.random.default_rng(5464190+phase).permutation(4)):
        acquire(j,phase,core,quick)
