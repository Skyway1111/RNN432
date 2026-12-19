"""Blind selection and score tables for the recipient intervention."""
import numpy as np
from scipy.special import logsumexp, ndtr
from az import field, impulse
from assign import groups, TEST, fname, root, folder, BLOCKS, TAPS, candidate, signal, PANEL, write
from time import process_time
from hashlib import sha256
import sys

REPORT=root/'selection'
REPORT.mkdir(exist_ok=True)
SIGNALS='increment leverage input mean veto error self pulse sdout'.split()
X=np.random.default_rng(881600).normal(size=(2048,10))
def assay(p,x):
    a,r,o=w=field.unpack(np.asarray(p,float),16,10)
    h=field.states(w,x)[0]
    z=h[-1]@o.T
    y=x.argsort(1)[:,-2]
    valid=a>0
    t=-h[:-1]@r.T/np.where(a,a,1.)
    inc=np.diff(np.pad(np.maximum.accumulate(x.clip(0),1),((0,0),(1,0))),axis=1).T
    rec=np.cumsum(inc,axis=0)-inc
    hold=ndtr(-rec[...,None])
    v=ndtr(-t)
    g=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    avg=lambda x:x.mean((0,1))
    e=avg(np.abs(v-hold))
    m=g-t*v
    incerr=np.sqrt(avg((h[1:]/np.where(a,a,1.)-inc[...,None])**2))
    lev=np.sqrt(avg(v)/avg((v-t*m).clip(0)).clip(1e-14))
    veto=(o[:-1].mean(0)-o[-1])*a
    gam=np.sqrt(((impulse.pulse(w)[0]-1)**2).mean(1))
    table=np.array([-incerr,lev,a,-avg(m),veto,-e,-r.diagonal(),-gam,a*o.std(0)])
    ranks=np.argsort(-np.where(valid,table,-np.inf),kind='stable')
    ids=np.where(valid[ranks],ranks,-1)
    acc=np.mean(z.argmax(1)==y)
    ce=np.mean(logsumexp(z,1)-z[np.arange(len(y)),y])
    return dict(c=ids[:,0],next=ids[0,1],e=e,rmse=incerr,beta=-r.diagonal(),p=valid.sum(),acc=acc,ce=ce,gamma=gam,lev=lev)
def gather(rows):
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}
def traj(w,x):
    return gather([gather([assay(p,x) for p in v]) for v in w])
def save(f,out):
    assert all(np.all(np.isfinite(v)) for v in out.values())
    write(f,**out)
def scores(s,mode):
    dst=REPORT/f'{s}-{mode}.npz'
    if dst.exists():return dict(np.load(dst))
    if mode=='F':
        f=dict(np.load(fname(s,'pred')))
        np.testing.assert_array_equal(f['pair'],candidate(f['pred'][0,-2]))
        assert tuple(f['arms'])==groups
        W=np.concatenate([f['pred'],f['alt'][None]])
        au=np.stack([assay(f['init'],PANEL)['c']])
        idx=[BLOCKS.index(k) for k in (2048,3072,4096)]
        a=traj(W[:,idx].transpose(1,0,2),PANEL)
        out=dict(pair=f['pair'],start=au[0],c=a['c'],lev=a['lev'],rmse=a['rmse'])
    else:
        f=dict(np.load(fname(s,dict(A='weights',B='long')[mode])))
        assert tuple(f['steps'])==(TAPS[:11] if mode=='A' else TAPS[11:])
        assert tuple(f['arms'])==(groups if mode=='A' else groups[:5])
        out=traj(f['states'][:,:,0],X)
        out['pair']=f['pair']
    save(dst,out)
    return out
def verify_score(p):
    base=assay(p,PANEL)
    other=signal(p,PANEL)
    for k,v in zip(SIGNALS,['instant','leverage','size',None,'veto','error','diag',None,None]):
        if v is None:continue
        i=SIGNALS.index(k)
        assert base['c'][i]==other[v].argmax()
    a,r,o=field.unpack(p,16,10)
    x=PANEL
    state=np.zeros((16,len(x)))
    M=np.zeros(len(x))
    E=[];I=[]
    for x0 in x.T:
        t=-(r@state)/a[:,None]
        E.append(np.abs(ndtr(t)-ndtr(M)))
        M1=np.maximum(M,x0)
        state=(r@state+np.outer(a,x0)).clip(0.)
        I.append((state/a[:,None]-(M1-M))**2)
        M=M1
    np.testing.assert_allclose(np.mean(E,(0,2)),base['e'],atol=1e-12)
    np.testing.assert_allclose(np.sqrt(np.mean(I,(0,2))),base['rmse'],atol=1e-12)
    keep=(a>0)
    np.testing.assert_allclose(base['lev'][keep],other['leverage'][keep],atol=1e-12)
def dev():
    for s in range(828000,828008):
        for arm in groups:
            f=np.load(folder/f'{s}-{arm}-8192-2048-1.0-1.npz')
            for p in f['states'][[1,-1],0]:
                verify_score(p)
    print('historical selection, error and leverage checks passed')
def digest(mode,seeds=TEST):
    h=sha256()
    for s in seeds:
        if mode=='F':tag='pred'
        else:tag='weights' if mode=='A' else 'long'
        data=dict(np.load(fname(s,tag)))
        if mode in ('A','B'):assert data['steps'][-1]==dict(A=16384,B=65536)[mode]
        for k in sorted(data):
            h.update(k.encode());h.update(data[k].tobytes())
    print(mode,len(seeds),h.hexdigest(),flush=True)
    if mode=='F':assert h.hexdigest()=='a39bf084c26ca9bcf682504f91f436f7848f8e7bb1b8ec200a26015932fd35fb'
    return h.hexdigest()
def main(mode,k,m):
    tic=process_time()
    if mode=='dev':
        dev()
    else:
        digest('F')
        if mode!='F':digest(mode)
        for s in TEST[k::m]:
            scores(s,mode)
            print(s,round(process_time()-tic,2),flush=True)
    print('CPU',process_time()-tic)
if __name__=='__main__':main(sys.argv[1],*(map(int,sys.argv[2:]) if len(sys.argv)>2 else (0,1)))
