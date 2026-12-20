"""Open held outcomes after lock.txt. Raw, paired counts by independent start."""
import sys
from time import process_time
import numpy as np
from blind import locked, read
from design import D,TMP,ARMS,METHODS,EARLY,inputs,digest,unpack,drives,variants,threshold,pulse
from independent import rules
from validate import intervals,FIELDS

COUNT = ('N','correct','miss','sameWrong','predictCorrect','wrongFix','correctBroken',
         'high','mid','low','misH','misM','misL','changed','forecastChange','pairHit',
         'lost','fixed','lostHit','fixedHit','predLost','predFixed','differentWrong','bothCorrect')
DOSE = ('N','targetCross','crossings','changedGates','dose2','logitEnergy','normW','newCut')
EXTRA = ('vUnion','vMiss','vAcc','vEst','expanded','sampleFalse','harsh','harshMiss','harshMass',
         'hiRisk','hiRiskMiss','hiRiskMass','worstUnion','worstMiss','maxFalse')


def counts(y,z,base,p,label,rank):
    # y is the forecast matrix, z true post, base true pre, p forecast pre.
    t=z[:,None]
    u=base[:,None]
    l=label[:,None]
    wrong=t!=l
    miss=y!=t
    fix=(u!=l)&~wrong
    loss=(u==l)&wrong
    switched=(u!=t)
    change=(p!=y)
    both=(u==p)&(t==y)&switched
    bands=[rank[:,None]==v for v in range(3)]
    rows = [np.ones_like(t),~wrong,miss,wrong&~miss,y==l,wrong&(y==l),~wrong&(y!=l),
            *bands,*(miss&b for b in bands),switched,change,both,loss,fix,both&loss,both&fix,
            (p==l)&(y!=l),(p!=l)&(y==l),wrong&miss&(y!=l),~wrong&~miss]
    assert len(rows)==len(COUNT)
    out=np.empty((y.shape[1],len(rows)),np.int64)
    for j,v in enumerate(rows): out[:,j]=np.count_nonzero(v,axis=0)
    return out


def direct(task,x,targets):
    # Independent tensor recurrence. The threshold exchange is done on the normalized
    # projected rows, with no lookup of the precomputed C++ masks or affine coefficients.
    import torch
    from az.panel import choices
    torch.set_num_threads(1)
    xx=torch.from_numpy(x)
    rows=torch.arange(len(x))
    outputs=[]
    for i in [0,1,4,5]:
        w = task[i]
        a,r,o = map(torch.from_numpy,unpack(w))
        h = torch.zeros((len(x),16),dtype=torch.float64)
        for j in range(9):
            h=torch.relu(xx[:,j,None]*a+h@r.T)
        b=h@r.T
        outputs.append((torch.relu(xx[:,9,None]*a+b)@o.T).argmax(1).numpy())
        if i==0:
            u=torch.from_numpy(targets.astype(np.int64))
            p=int(pulse(w)[0])
            t=-b/a
            t[:,p]=torch.inf
            np.testing.assert_array_equal(t.abs().argmin(1).numpy(),targets)
            cross=b.clone()
            cross[:,p]=a[p]*(b[rows,u]/a[u])
            cross[rows,u]=a[u]*(b[:,p]/a[p])
            edits=[(torch.relu(xx[:,9,None]*a+v)@o.T).argmax(1).numpy() for v in [cross,2*b-cross]]
    stock,label=choices(np.stack(task)[[0,1,4,5]],x)
    np.testing.assert_array_equal(stock,outputs)
    np.testing.assert_array_equal(label,x.argsort(1)[:,-2])
    return np.array(outputs[:2]+edits+outputs[2:]),label


def effects(v,w,b,old,q,x,stat):
    n=len(x)
    p,r=pulse(w)
    ix=np.arange(n)
    t=-b/v[:16]
    t0=-old/w[:16]
    cross=sum(np.sum((t[:,j+1:]<t[:,j:j+1])!=(t0[:,j+1:]<t0[:,j:j+1])) for j in range(15))
    hit=np.sum((t0[:,p]<t0[ix,q])!=(t[:,p]<t[ix,q]))
    d=b+x[:,9:10]*v[:16]
    d0=old+x[:,9:10]*w[:16]
    diff=d.clip(min=0)@unpack(v)[2].T-d0.clip(min=0)@unpack(w)[2].T
    diff-=diff.mean(1,keepdims=True)
    return [n,hit,cross,np.sum((d>0)!=(d0>0)),np.square(b-old).sum(),np.square(diff).sum(),
            n*np.linalg.norm(v-w),stat[-3]]


def summarize(out,y,z):
    np.testing.assert_array_equal(out[:,11],y)
    np.testing.assert_array_equal(out[:,12],z)
    q=out[:,1]
    p=out[:,2]
    any_bad=out[:,13]>0
    wrong=(y!=z)
    assert np.all(~wrong|any_bad)
    assert np.all(~wrong|(out[:,10]==0))
    def band(t):
        s=q>t
        return [s.sum(),np.sum(wrong&s),np.sum(p[s])]
    extra = [*(np.sum(out[:,j]*(1-out[:,j])) for j in [1,2,3,4]),
             np.sum(any_bad & (out[:,10]==1)),np.sum(wrong&(out[:,10]==1)),
             *band(.1),*band(.01),q.max(),p.max(),out[:,8].max()]
    assert len(extra)==len(EXTRA)
    return np.r_[out.sum(0),extra]


def panel(j,age,panel,w,*,audit_all):
    f = read(j,age,panel)
    y,stat,early,bits,ids,q = f
    task=variants(w,j)
    x=inputs(j,age,panel)
    z,label=direct(task,x,q)
    b,old=drives(w,x)
    rank=np.minimum((x[:,:9]>x[:,9:10]).sum(1),2)
    pair = np.array([counts(p,t,z[0],y[0],label,rank) for p,t in zip(y,z,strict=True)])
    ep=counts(early,z[0],z[0],early,label,rank)
    assert not np.any((early!=z[0,:,None])&(bits==0))
    np.testing.assert_array_equal(ids,[pulse(v) for v in task])
    edits,_=threshold(w,old)
    doses=[]
    moments=[]
    audits=[]
    sample=len(x) if audit_all else 256
    row=np.arange(sample)
    for arm,v in enumerate(task):
        d = edits[arm-2] if arm in (2,3) else drives(v,x)[1] if arm else old
        # Independent row-wise direct computation also verifies the new threshold arms.
        t = ((d+x[:,9:10]*v[:16]).clip(min=0)@unpack(v)[2].T).argmax(1)
        np.testing.assert_array_equal(t,z[arm])
        doses.append(effects(v,w,d,old,q if arm not in (4,5) else pulse(w)[1],x,stat[arm]))
        num = min(128,sample)
        for col,(guess,bad,prob) in enumerate(rules(v,d[:num],x[:num,-1])):
            np.testing.assert_array_equal(guess,y[arm,:num,col])
            if col==0: oracle=bad,prob
        out=intervals(v,x[:sample],d[:sample],9)
        np.testing.assert_allclose(oracle[1],out[:num,1],atol=5.e-14,rtol=0)
        np.testing.assert_array_equal(oracle[0],out[:num,13])
        if audit_all:
            np.testing.assert_allclose(out[:,1].sum(),stat[arm,1],atol=1.e-8,rtol=0)
            assert out[:,13].sum()==stat[arm,3]
        audits.append(summarize(out,y[arm,:sample,0],z[arm,:sample]))
        moments.append(out[:,[1,2,3,4,6,7]])
    early_audit=intervals(w,x[:sample],b[:sample],8)
    np.testing.assert_array_equal(early_audit[:,13],bits[:sample,2])
    audits.append(summarize(early_audit,early[:sample,2],z[0,:sample]))
    moments.append(early_audit[:,[1,2,3,4,6,7]])
    data=np.array(moments)
    # Independent-prefix variance of conditional accuracy and cross-arm fidelity.
    rms=np.sum(data**2,axis=1)
    cov=np.sum(data[:, :,2]*data[:, :,3],axis=1)
    edits2=np.sum((data[:,:,3]-data[0,:,3]-data[:,:,2]+data[0,:,2])**2,axis=1)
    values=[pair,stat,ep,bits.sum(0),np.array(doses),np.array(audits),rms,cov,edits2]
    return values


KEYS=('counts','risk','early','early_any','doses','audit','squares','cov','edit2')


def check_locks(jobs,manifest):
    print('Checking all locked prediction digests before scoring')
    for j,a in jobs:
        for p in range(2):
            assert digest(read(j,a,p))==manifest[j,a,p]


def run(mode):
    jobs,w,manifest = locked()
    if mode=='quick':
        sel=np.where((jobs[:,1]==65536)&(jobs[:,0]==0))[0]
        jobs,w=jobs[sel],w[sel]
    check_locks(jobs,manifest)
    t=process_time()
    data=[]
    for (j,age),v in zip(jobs,w):
        path=TMP/f'counts{j}_{age}.npz'
        if mode=='resume' and path.is_file():
            with np.load(path) as z: row=[z[k] for k in KEYS]
        else:
            row=[panel(j,age,p,v,audit_all=age!=16384) for p in range(2)]
            row=[np.array(a) for a in zip(*row,strict=True)]
            if mode!='quick': np.savez(path,**dict(zip(KEYS,row,strict=True)))
        data.append(row)
        print('scored',j,age,round(process_time()-t,3),digest(row)[:16])
    arrays=[np.array(a) for a in zip(*data,strict=True)]
    if mode=='quick' and not (D/'counts.npz').exists():
        np.savez(TMP/'quick.npz',**dict(zip(KEYS,arrays,strict=True)))
        return
    if mode in ('quick','verify'):
        with np.load(D/'counts.npz') as z:
            for k,v in zip(KEYS,arrays,strict=True):
                np.testing.assert_array_equal(z[k][sel] if mode=='quick' else z[k],v)
        print('Replayed all requested count cells and analytic summaries exactly')
    else:
        np.savez_compressed(D/'counts.npz',jobs=jobs,**dict(zip(KEYS,arrays,strict=True)))
    print('digest',digest(arrays))


if __name__=='__main__':
    run(sys.argv[1])
