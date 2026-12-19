"""Separate native sensitivity. Same signatures at doubled cached point budgets."""
from time import process_time,perf_counter_ns
import ctypes as ct
import sys
import points
import refine
import flow
from study import *
from native_clock import job,elapsed
from rate import inputs

LEVELS=(0,3,8)
NAMES=('sweep','stagger2','lattice2','flow','refined')

def compare(g,dev,spot=False):
    os.sched_setaffinity(0,{3})
    wires,a=inputs(g,dev)
    w=wires[:16]
    z=w.astype('f')
    levels,names,root=((7,),NAMES[:3],2411060) if spot else (LEVELS,NAMES,2400490 if dev else 2411030)
    gen=rng(root,g)
    times=np.empty((len(w),len(levels),3,len(names)),np.int64)
    output=np.empty((len(w),len(levels),len(names)))
    state=rng(root+1,g).bit_generator.random_raw((4,8))
    t=process_time()
    for kk,k in enumerate(levels):
        B=int(CAPS[k])
        bank,shape,*_=points.grid(k,2)
        lat=points.lattice(k,2)[0]
        if not spot:
            f,r=flow.geometry(flow.multiplicity(B))
            refine.solve(unpack(w[0]),B)
            flow.eval_set(w[0],f,r,B)
        for i in gen.permutation(len(w)):
            j=job(k,w[i],z[i],state)
            j.p[12],j.p[13],j.p[14]=bank.ctypes.data,shape.ctypes.data,lat.ctypes.data
            j.d[5],j.d[6]=len(shape),lat.shape[1]
            val=ct.c_double()
            for h in range(3):
                for a0 in gen.permutation(len(names)):
                    if a0<3:
                        d=elapsed(ct.byref(j),(0,6,7)[a0],0,ct.byref(val))
                        y=val.value
                    else:
                        v=w[i]
                        start=perf_counter_ns()
                        if a0==3:y=flow.eval_set(v,f,r,B)[0]
                        else:y=refine.solve(unpack(v),B)[0]
                        d=perf_counter_ns()-start
                    times[i,kk,h,a0]=d
                    output[i,kk,a0]=y
        np.testing.assert_allclose(output[:,kk],a['model'][:len(w),k,[0,6,7,2,3][:len(names)],0],rtol=0,atol=2e-7)
    if spot:return times[:,0]
    save(OUT/f'challenge{g}.npz',clock=times)
    print('challenge',g,len(w),sha(times),round(process_time()-t,2),flush=True)

def summarize(dev,spot=False):
    import report
    if spot:
        clocks=load(OUT/'paired.npz')['clock']
        archived=[]
        for g in GROUPS:
            a=load(OUT/f'forecast{g}.npz')['model']
            np.testing.assert_array_equal(a[:,:-1,7],a[:,1:,5])
            t=np.median(load(OUT/f'time{g}.npz')['clock'],2)
            archived.append(t[:,1:,7]/t[:,:-1,0])
    else:
        clocks=[load(OUT/f"challenge{0 if dev else g}.npz")['clock'] for g in GROUPS]
    rows=[]
    for s in range(2):
        for b,label in enumerate(BASES+('bases',)):
            groups=[2*b+s] if b<6 else range(s,12,2)
            rows.append((label,report.NAMES[s+1],groups))
    rows.extend((report.PANEL[1 if g<15 else 2],report.NAMES[(g-12) if g<15 else g-14],[g])
                for g in range(12,17))
    results=[]
    for name,scale,G in rows:
        clock=np.concatenate([clocks[g] for g in G])
        if spot:
            pairs=np.concatenate([archived[g] for g in G])
            for k,ratio in enumerate(pairs.T):
                results.append((name,scale,k,'lattice2_archived',len(ratio),np.nan,
                    *np.quantile(ratio,(.5,.1,.9)),np.mean(ratio<=1)))
            clock=clock[:,None]
        for a,k in enumerate((7,) if spot else LEVELS):
            for j,m in enumerate(NAMES[:clock.shape[-1]]):
                ratio=np.median(clock[:,a,:,j]/clock[:,a,:,0],axis=1)
                results.append((name,scale,k,m,len(clock),np.median(clock[:,a,:,j])/1000,
                    *np.quantile(ratio,(.5,.1,.9)),np.mean(ratio<=1)))
    report.write(OUT/('paired.tsv' if spot else 'challenge.tsv'),('suite','scale','level','method','models','us','vs_sweep',
                 'p10','p90','fraction_no_slower'),results)

if __name__=='__main__':
    if sys.argv[1]=='summary':summarize('dev' in sys.argv)
    elif sys.argv[1]=='spot':
        if sys.argv[2]=='full':save(OUT/'paired.npz',clock=np.stack([compare(g,False,True) for g in GROUPS]))
        summarize(False,True)
    else:
        for g in map(int,sys.argv[2:]):compare(g,sys.argv[1]=='dev')
