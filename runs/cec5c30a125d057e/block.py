"""Exploratory complementary recurrent block after opening primary results."""
from concurrent.futures import ThreadPoolExecutor
from time import process_time
import sys
import numpy as np
from model import HERE,AGE,RNG,advance,batches,parts
from trial import collect,digest
from panel import Panel,full


def one(i,d,pilot):
    _,n,u=d['before'][i]
    j=d['j'][i]
    model=n.copy()
    r=parts(model[0])[1]
    donor=parts(u[0])[1]
    r[j]=donor[j]
    r[:,j]=donor[:,j]
    other=parts(d['w'][i,list(d['names']).index('Ncontext:0')])[1]
    mask=np.ones_like(r,bool)
    mask[j]=False
    mask[:,j]=False
    np.testing.assert_array_equal(np.where(mask,other,r),donor)
    np.testing.assert_array_equal(np.where(mask,r,other),parts(n[0])[1])
    rng=RNG([2440422+i if pilot else 2448000+i,AGE])
    x=RNG([2440800+i if pilot else 2452000+i,AGE]).normal(size=(4096,10))
    panel=Panel(x)
    w=[model[0].copy()]
    for t in range(0,2048,256):
        advance(model,AGE+1024+t,batches(rng,256))
        if t+256 in (256,1024,2048):
            w.append(model[0].copy())
    return dict(w=np.stack(w),z=np.stack([panel.inspect(a,j,j)[0][:5] for a in w]))


def run(n,pilot,check):
    tic=process_time()
    d=full('.cache/8192_22_24' if pilot else 'raw8192')
    z=[]
    with ThreadPoolExecutor(2) as pool:
        for i,y in enumerate(pool.map(lambda k:one(k,d,pilot),range(n))):
            z.append(y)
            if (i+1)%32==0:
                print(i+1,round(process_time()-tic,3),flush=True)
    out=collect(z)
    if check: assert digest(full('block'))==digest(out)
    elif not pilot: np.savez(HERE/'block.npz',**out)
    print('incident block',digest(out),round(process_time()-tic,3))


def report():
    from report import Cohort,Resample
    d=full('block')
    n=len(d['z'])
    b=Resample(n,2459006)
    c=Cohort(AGE,full('raw8192'),full('panels')[str(AGE)])
    print('\nEXPLORATORY. Added after opening main results. Same suffix and panel as paired N,U. n',n,digest(d))
    print('Incident = all 31 recurrent entries touching j from U, everything else from N at release.')
    print('Context = complementary 225 recurrent entries. Whole = NR. All continue ordinarily. PCG64 2459006.')
    for idx,r in enumerate((0,256,1024,2048)):
        incident=d['z'][:,idx,0]-c.v('N',r)[:n]
        whole=c.diff('NR',r)[:n]
        context=c.diff('Ncontext',r)[:n]
        for label,m in (('neg',c.neg[:n]),('pos',~c.neg[:n])):
            for name,x in [('incident',incident),('context',context),('whole',whole),
                           ('whole minus incident',whole-incident),('interaction',whole-context-incident)]:
                b.emit(f'{r} {label} {name}',x,mask=m)


if __name__=='__main__':
    if sys.argv[1]=='report': report()
    else: run(int(sys.argv[1]),'pilot' in sys.argv,'check' in sys.argv)
