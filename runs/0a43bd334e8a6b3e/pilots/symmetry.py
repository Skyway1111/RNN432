"""Calibration by rank symmetries on development copies."""
import numpy as np
import sys
from check_design import *
from balance import roles
from center import TMP

def change(tab,kind):
    r=tab.reshape(-1,22)
    t=r.copy()
    a,b,k=t[:,10:13].astype(int).T
    h=np.arange(len(t))
    if kind=='swap':
        t[h,a],t[h,b]=t[h,b],t[h,a]
        t[:,10:12]=r[:,[11,10]]
    elif kind=='tail':
        mask=np.ones((len(t),10),bool)
        mask[h[:,None],np.c_[a,b,k]]=False
        slots=np.nonzero(mask)[1].reshape(-1,7)
        t[h[:,None],slots]=t[h[:,None],slots[:,::-1]]
    elif kind in ('plus','minus','reflect','mix'):
        slots=np.arange(10)[None]
        if kind=='plus':perm=(slots+1)%k[:,None]
        if kind=='minus':perm=(slots-1)%k[:,None]
        if kind=='reflect':perm=k[:,None]-1-slots
        if kind=='mix':perm=(slots+(k//2)[:,None])%k[:,None]
        perm=np.where(slots<k[:,None],perm,slots)
        t[h[:,None],perm]=r[:,:10]
        t[:,10],t[:,11]=perm[h,a],perm[h,b]
    elif kind=='lag':
        t[h,a],t[h,b]=t[h,b],t[h,a]
        t[:,10:12]=r[:,[11,10]]
        t=change(t,'reflect')
    else:raise ValueError(kind)
    aa,bb,kk=t[:,10:13].astype(int).T
    assert np.all(t[h,aa]>t[h,bb]) and np.all(t[h,bb]>t[h,kk])
    return t.reshape(tab.shape)

def symdata(block,scheme,kind,choices=48,num=12):
    filename=TMP/f'mirror.{scheme}.{block}.{kind}.{choices}.{num}.npy'
    if filename.exists():return np.load(filename)
    tab=options(block,choices=choices,scheme=scheme)
    target=get_proxy(96)[...,:num]
    w=dev(96,2420700)[...,:num,:]
    d=measure(change(tab,kind),w)
    y=((d-target)/np.sqrt(np.mean(target*(1-target),axis=(0,2)))[:,None]).astype('f')
    np.save(filename,y)
    return y

def cv(rows,i,choices=48,amt=.5,beta=.35):
    y=rows[:,:,np.arange(6)!=i]
    mean=y.mean(-1,keepdims=True)
    x=y+(beta-1)*mean
    z=x.reshape(*x.shape[:2],-1)
    return z/np.sqrt(z.shape[2])

def test(n,scheme,reps=4,quick=False):
    kinds=['swap'] if quick else ['swap','tail','plus','minus','reflect','lag','mix']
    choices=8 if quick else 48
    dataset=group(n,scheme,choices)
    t,y,h,f=dataset
    views=[np.concatenate([symdata(b,scheme,tag,choices) for b in range(n)],axis=1) for tag in kinds]
    modes=[(1.,[]),(.7,[0])] if quick else [(1.,[]),(.5,[0]),(.5,[1]),(.7,[0,1]),(.6,[2,3,4]),(.7,[0,1,2,3,4,5,6]),(1.2,[0,1,2,3,4,5,6]),(.7,[0,4,5])]
    hold=[[] for _ in modes]
    seen=[[] for _ in modes]
    for i in range(6):
        central=cv(y,i)
        aug=[cv(v,i) for v in views]
        for r,(amp,fr) in enumerate(modes):
            features=[.5*f,central]+[amp*aug[a]/np.sqrt(len(fr)) for a in fr]
            matrix=np.concatenate(features,axis=2).astype('f')
            matrix*=t[:,:,-1:]*len(t[0])
            matrix=matrix.transpose(1,0,2).copy()
            for q in range(reps):
                s=pick(matrix,2424500+q,passes=6)
                w=t[s,np.arange(len(s)),-1]
                out=np.einsum('r,rabc->abc',w/w.sum(),h[s,np.arange(len(s))])
                hold[r].append(out[i])
                seen[r].append(out[np.arange(6)!=i])
    for mode,A,B in zip(modes,hold,seen):
        a,b=np.stack(A),np.concatenate(B)
        def loss(z):return np.round(np.mean(z*z,(0,2))*312.5*n,3)
        print(n,scheme,mode,loss(a),loss(a-a.mean(-1,keepdims=True)),loss(b),
              np.round(np.mean(a.reshape(6,-1)**2,1)*312.5*n,3),flush=True)

if __name__=='__main__':
    quick='quick' in sys.argv
    test(int(sys.argv[1]),sys.argv[2],1 if quick else 5,quick)
