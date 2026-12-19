"""Independent checks with an untied last use and PyTorch AdamW."""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from model import AGE, ARMS, HERE, P, RNG, advance, batches, prefix, rows


def untied(s,j,x,age,masks=None):
    w,m,v=torch.tensor(s,dtype=torch.float64)
    w.requires_grad_()
    a,r,o=w.split([16,256,160])
    r=r.view(16,16)
    o=o.view(10,16)
    x=torch.tensor(x.T,dtype=w.dtype)
    y=x.argsort(dim=1,stable=True)[:,-2]
    h=torch.zeros((len(x),16),dtype=w.dtype)
    def gate(z,t,col=slice(None)):
        if masks is None:
            return z.relu()
        return z.relu().detach()+(z-z.detach())*torch.tensor(masks[t,:,col])
    for t,u in enumerate(x[:,:9].T):
        h=gate(h@r.T+u[:,None]*a,t)
    last=gate(h@r.T+x[:,9,None]*a,9)
    logits=last@o.T
    loss=F.cross_entropy(logits,y)
    z,g=x[:,:9].sort(dim=1,stable=True)
    S,M=z[:,-2:].T
    p=g[:,-1]
    post=torch.special.ndtr(-M)/torch.special.ndtr(-S)
    upper=(x[:,9]>=S)
    # Soft replacement conditional on prefix and last above S. Differentiate
    # only one new row in the last use, all other leaves are constants.
    term=r[j].detach().clone().requires_grad_()
    unit=gate(h.detach()@term+x[:,9]*a[j].detach(),9,j)
    scores=logits.detach()+(unit-last[:,j].detach())[:,None]*o[:,j].detach()
    q=F.one_hot(y,10).double()
    q[upper]=0
    q[upper,p[upper]]=post[upper]
    q[upper,9]=1-post[upper]
    correction,=torch.autograd.grad(F.cross_entropy(scores,q)-F.cross_entropy(scores,y),term)
    native,=torch.autograd.grad(loss,w)
    edited=native.clone()
    edited[rows(j)]+=correction
    def adam(g):
        rate=.01*min(1,age/16384)*max(.01,.01**(age/524288))
        mom=.9*m+.1*g
        var=.999*v+.001*g*g
        delta=(mom/(1-.9**(age+1)))/((var/(1-.999**(age+1))).sqrt()+1e-8)
        new=w.detach()*(1-.001*rate)-rate*delta
        return torch.stack([g,new,mom,var]).numpy()
    signed=torch.sign(a[j])*(o[:-1,j].mean()-o[-1,j])
    qbar=torch.special.ndtr(h@r[j]/a[j])
    ret={'N':adam(native),'U':adam(edited)}
    for arm,mass in [('P',.5*qbar*(1-qbar)**9),('K',torch.ones_like(qbar)/30)]:
        g=native.clone()
        g[rows(j)]+=(signed*(h.T@mass)/len(h)).detach()
        ret[arm]=adam(g)
    return ret


def audit(s,x,age,j):
    errs=[]
    worst=np.zeros(3)
    logs=None
    expected=untied(s,j,x,age)
    for arm in ARMS:
        g=np.empty(P,dtype=np.float32)
        z=s.copy()
        d=advance(z,age,x[None],arm,j,logs,log=True,gradient=g)
        if arm=='U':
            logs=d
        if arm in expected:
            truth=expected[arm]
            errs.append(abs(np.vstack([g,z])-truth).max(1))
        mask=np.zeros(P,bool)
        mask[rows(j)]=True
        delta=z[0].astype(float)-s[0]
        lengths=np.array([np.linalg.norm(delta[b]) for b in (mask,~mask)])
        np.testing.assert_allclose(lengths,d[0,1:3],rtol=1.e-13)
        if arm in 'HRLI':
            worst[:2]=np.maximum(worst[:2],abs(lengths/logs[0,1:3]-1))
        if arm=='G':
            worst[2]=max(worst[2],abs(np.linalg.norm(delta)/np.linalg.norm(logs[0,1:3])-1))
        if arm in 'HRAI':
            assert np.isclose(abs(d[0,0]),abs(logs[0,0]),rtol=1.e-6,atol=1.e-7)
    return np.max(errs,0),worst


def pilot():
    s=prefix(2440001,2440101,AGE)
    x=batches(RNG(2440600),1)[0]
    for j in (int(s[0,:16].argmax()), int(s[0,:16].argmin())):
        err,worst=audit(s,x,AGE,j)
        print('development untied',j,'abs g,w,m,v',err,'post-Adam length rel',worst)
        assert err[0]<1e-5 and err[1]<1e-6 and max(worst)<.0005


def quadrature():
    # Integrate actual final gate and both leader quantiles, split at all ties.
    nodes,weights=np.polynomial.legendre.leggauss(12)
    def rule(a,b):
        return (a+b)/2+(b-a)*nodes/2,(b-a)*weights/2
    worst=0
    for z in np.linspace(0,1,27):
        total=0.
        for Q,w in zip(*rule(z,1)):
            for start,end in ((0,z),(z,Q)):
                H,u=rule(start,end)
                # H and Q are tail probabilities of the top two.
                # A positive gate opens for v tail < z.
                total+=w*72*(1-Q)**7*(u@(np.minimum(H,z)-z*(H/Q)))
        worst=max(worst,abs(total-.5*z*(1-z)**9))
    q,w=rule(0,1)
    ideal=w@(72*q*q*(1-q)**7)/6
    print('order-statistic integral max error',worst,'perfect-tracking mean',ideal)
    assert worst<1e-14 and abs(ideal-1/30)<1e-14


def recompute(index):
    from trial import trajectory,AGES
    from panel import full
    actual=trajectory(index)
    for age in AGES:
        stored=full(f'raw{age}')
        for k in actual[age]:
            expected=stored[k] if k=='names' else stored[k][index]
            np.testing.assert_array_equal(expected,actual[age][k])
        print('byte-exact replay',index,age,'all',len(stored['names']),'weights, doses and cuts')


def start_checks():
    from trial import AGES, MAIN, SIDE, identifiers
    from panel import full
    quadrature()
    for age in AGES:
        raw=full(f'raw{age}')
        stats=[]
        for i,j in enumerate(raw['j']):
            q=batches(RNG([identifiers(i)[2],age]),1)[0]
            stats.append(audit(raw['before'][i,0],q,age,j))
        diff,worst=map(np.stack,zip(*stats))
        print('untied N,U,P,K age',age,'cases',len(stats),'max abs g,w,m,v',diff.max(0),
              'median',np.median(diff,0),'max relative matched steps row,rest,global',worst.max(0))
        # Strong late models occasionally flip a gate by floating-point roundoff.
        print('cases with |dg| > 2e-5',np.flatnonzero(diff[:,0]>2e-5))
        assert np.median(diff[:,0])<2e-5 and np.median(diff[:,1])<1e-6
        arms=MAIN if age==AGE else SIDE
        for i in range(2):
            begin=raw['before'][i,0]
            q=batches(RNG([identifiers(i)[2],age]),1024)
            ls=None
            for arm in arms:
                s=begin.copy()
                lengths=[]
                internal=[]
                for k in range(1024):
                    old=s[0].astype(float)
                    step=advance(s,age+k,q[k:k+1],arm,raw['j'][i],
                                 None if ls is None else ls[k:k+1],log=True)
                    internal.append(step)
                    delta=s[0]-old
                    mask=np.zeros(P,bool)
                    mask[rows(raw['j'][i])]=True
                    lengths.append([step[0,0],np.linalg.norm(delta[mask]),np.linalg.norm(delta[~mask]),0,0,0])
                np.testing.assert_allclose(lengths,np.concatenate(internal)*[1,1,1,0,0,0],rtol=1e-13)
                if arm=='U':
                    ls=np.concatenate(internal)
                idx=list(raw['names']).index(arm+':0')
                np.testing.assert_array_equal(s[0],raw['w'][i,idx])
                if arm in 'HRLI':
                    assert abs(np.asarray(lengths)[:,1:3]/ls[:,1:3]-1).max()<.01
            print('independent actual step trace replay',age,i,arms,'all 1024 updates')


def outlier():
    # FP32 recurrence with each FMA rounded to float32. Compare the derivative masks at fixed W.
    from model import parts
    age,i=4096,22
    with np.load(HERE/'raw4096.npz') as z:
        s,j=z['before'][i,0],z['j'][i]
    x=batches(RNG([2446000+i,age]),1)
    a,r,_=parts(s[0])
    fp=np.zeros((1024,16),np.float32)
    dp=fp.astype(float)
    mask=[]
    count=0
    for step,u in enumerate(x[0]):
        raw=u[:,None]*a
        for k in range(16):
            raw=(raw+fp[:,k,None].astype(float)*r[:,k]).astype(np.float32)
        ideal=dp@r.astype(float).T+np.outer(u.astype(float),a)
        different=np.argwhere((raw>0)!=(ideal>0))
        for case,site in different:
            print('gate check',age,i,'step,row,unit zero based',step,case,site,
                  'FMA',raw[case,site],'FP64',ideal[case,site])
            count+=1
        mask.append(raw>0)
        fp=raw.clip(0)
        dp=ideal.clip(0)
    other=untied(s,j,x[0],age,np.stack(mask))
    corrected=[]
    for a in 'NUPK':
        g=np.empty(P,dtype='f')
        state=s.copy()
        advance(state,age,x,a,j,gradient=g)
        corrected.append(abs(np.vstack([g,state])-other[a]).max(1))
    print('changed gates',count,'derivative-only replay max errors g,w,m,v',np.max(corrected,0))
    assert np.max(corrected,0)[0]<1e-5


if __name__=='__main__':
    torch.set_num_threads(1)
    if len(sys.argv)==1:
        pilot()
        quadrature()
    elif sys.argv[1]=='check':
        start_checks()
        outlier()
    elif sys.argv[1]=='outlier':
        outlier()
    else:
        recompute(int(sys.argv[1]))
