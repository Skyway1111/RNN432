"""All predictions lock before any primary reference counts."""
import hashlib,sys,time
import numpy as np
from law import TMP,D,model,contexts,rng
from predict import METHODS,forecast,bands
from rival import shadow

J,C,H=8,128,512
NAMES=tuple(METHODS)+('shadow',)
CLEAN=('six','two','four','full','trace','linear','frozen','no_q','cheap','anchor','exposed_mean','shadow','two_trace','local_mask')


def path(b,j):
    return TMP/f'p{b}_{j}.npz'


def sha(data):
    h=hashlib.sha256()
    for name in sorted(data):
        h.update(name.encode());h.update(np.ascontiguousarray(data[name]).tobytes())
    return h.hexdigest()


def generate(b,j,n=C,pilot=False):
    w=model(b,j,5660000 if pilot else 5661000)
    ctx=contexts([5660070+b if pilot else 5662000+b,j],n)
    data=dict(w=w,ctx=ctx)
    clock=[]
    for k,weight in enumerate(w):
        for method in NAMES if k else CLEAN:
            t=time.process_time();s=time.perf_counter()
            if method=='shadow':
                p,cost=shadow(weight,ctx)
            else:p,cost=forecast(weight,ctx,method)
            clock.append((time.process_time()-t,time.perf_counter()-s))
            data[f'p{k}{method}']=p
            data[f'c{k}{method}']=cost
    return data,np.array(clock)


def smoke():
    for b in [0,2,5]:
        t=time.process_time()
        d,_=generate(b,27,8,True)
        print('smoke',b,'CPU sec/context',(time.process_time()-t)/8,sha(d))
        v=rng([5660080,b])
        perm=v.permutation(16);scale=np.exp(v.uniform(-1,1,16))
        w=d['w'][1];ctx=d['ctx']
        wp=np.concatenate((w[:16][perm]*scale,(w[16:272].reshape(16,16)[perm][:,perm]*(scale[:,None]/scale)).ravel(),
            (w[272:].reshape(10,16)[:,perm]/scale).ravel()))
        for name in ['six','two','full','trace','shadow','frozen','anchor','local_mask']:
            p,c=shadow(wp,ctx) if name=='shadow' else forecast(wp,ctx,name)
            e=abs(d['p1'+name]-p).max()
            print('gauge',b,name,e)
            assert e<1e-6
        p=forecast(np.zeros_like(w),ctx,'six')[0]
        expected=np.column_stack((ctx[:,4]==0,np.zeros(len(ctx)),ctx[:,3]==0))
        np.testing.assert_allclose(p,np.repeat(expected[:,None,:],6,axis=1),atol=1e-12)


def predict(part=0,step=1):
    for j in range(int(part),J,int(step)):
        for b in range(6):
            f=path(b,j)
            if not f.exists():
                d,clock=generate(b,j)
                np.savez(f,**d,clock=clock)
            with np.load(f) as a:
                x={k:a[k] for k in a.files if k!='clock'}
                print('forecast',b,j,sha(x),a['clock'].sum(0),flush=True)
    if int(step)==1: print('forecast digest',digest())


def digest():
    hashes=[]
    for b in range(6):
        for j in range(J):
            with np.load(path(b,j)) as a:hashes.append(sha({k:a[k] for k in a.files if k!='clock'}))
    return hashlib.sha256(''.join(hashes).encode()).hexdigest()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
