"""Probe two successive record opportunities, without any training interventions active."""
import sys
from scipy.special import ndtr,ndtri,logsumexp
from common import *
from features import path

ORDER = np.array([1.,-1.])[None,:,None]


class Panel:
    def __init__(self,n,seed):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n,8))
        m = np.arange(n)
        b,a = x.argsort(1)[:,-2:].T
        M,S = x[m,a],x[m,b]
        H,L = ndtr(-M),ndtr(S)
        u = x.copy()
        u[m,a],u[m,b] = S,M
        lo = ndtri(L[:,None]*rng.random((n,2)))
        hi = -ndtri(H[:,None]*rng.random((n,2)))
        assert (lo<S[:,None]).all() and (hi>M[:,None]).all()
        self.x,self.a,self.b = np.stack([x,u],1),a,b
        self.mass = np.minimum(H,L)**2
        self.p = self.mass/self.mass.sum()
        self.lo,self.hi = lo,hi
        self.first,self.next = hi[:,0],hi[:,1]
        self.order = np.stack((a,b),1)
        self.y = np.stack([self.order[:,::-1],self.order,self.order,
                           np.repeat((8+hi.argmin(1))[:,None],2,axis=1)],axis=2)
        self.pair = self.y[:,:,:3]
        self.rival = self.pair[:,::-1]


def compare(logits,y):
    truth = np.take_along_axis(logits,y[...,None],-1)
    return (logits>=truth).sum(-1)==1


def strength(w,ix):
    a,r,o = unpack(w)
    j,I,k,J = ix[0],ix[1:4],ix[4],ix[5:8]
    u,B,A = select(w)
    Q = path(w)
    g = Q[I,j]
    hit = np.isin(B,I)
    n = np.linalg.norm
    extra = Q.copy()
    extra[I,j] = 0
    eq = ((a*o[:8].std(0))**2)
    return dict(A=A,Y=np.log1p(A),src=u,same=float(u==j),hit=hit.mean(),F=select(w,j,I).gain,
                fixed=np.log1p(select(w,j,I).gain),q=n(g),qlog=np.log1p(n(g)),all=n(Q),elseQ=n(extra),
                otherSource=n(np.delete(Q,j,axis=1)),sameRest=n(extra[:,j]),oldMass=eq[I].sum()/eq.sum(),
                neg=(a[I]<0).mean(),sender=a[j],raw=-r[I,j].mean(),positive=float(a[j]>0),
                readout=n(o[:8].std(0)),pol=polarity(w),inh=(r[I,j]<0).mean(),peak=g.max())


def choice(w,x,ref=None):
    a,r,o = unpack(w)
    v = run(w,x)@o.T
    y = x.argsort(1)[:,-2]
    ix = np.arange(len(y))
    z = v.argmax(1)
    ok = compare(v,y)
    A = x[:,:8].max(1)
    B = np.partition(x[:,:8],6,axis=1)[:,6]
    H = x[:,8]>A
    L = x[:,8]<B
    cut = x[:,9]<B
    st = dict(acc=ok.mean(),ce=np.mean(logsumexp(v,1)-v[ix,y]),tie=np.mean((v==v.max(1,keepdims=True)).sum(1)>1),
              x9=ok[H].mean(),x10=ok[x[:,9]>x[:,:9].max(1)].mean(),old=ok[y<8].mean(),new=ok[y>=8].mean(),
              iidHL=ok[H&cut].mean(),iidLL=ok[L&cut].mean(),iidHH=ok[H&(x[:,9]>A)].mean(),
              maxRank=(z==x.argmax(1)).mean())
    if ref is None: ref=z
    st.update(switch=np.mean(z!=ref),newwin=np.mean(ok&(z!=ref)),newloss=np.mean((ref==y)&(z!=ref)),
              diffwrong=np.mean((z!=ref)&(ref!=y)&(z!=y)))
    return st,z


def probe(w,ix,q,detail=True):
    # Dimensions are prefix, order, ending, receiver. Endings LL, LH, HL, HH.
    a,r,o = unpack(w)
    j,I,k,J = ix[0],ix[1:4],ix[4],ix[5:8]
    u,B,_ = select(w)
    read = o[q.a]-o[q.b]
    wt = (o[:8].std(0)*a)**2
    wt /= wt.sum()
    h8 = run(w,q.x)@r.T
    l = (h8+q.lo[:,0,None,None]*a).clip(min=0)
    h = (h8+q.hi[:,0,None,None]*a).clip(min=0)
    ends = np.stack([q.lo[:,1],q.hi[:,1]],1)[:,None,:,None]*a
    low,high = (s@r.T for s in (l,h))
    p = np.concatenate((low[:,:,None]+ends,high[:,:,None]+ends),axis=2)
    act = p.clip(min=0)
    logits = act@o.T
    choices = logits.argmax(-1)
    good = compare(logits,q.y)
    pairs = (np.take_along_axis(logits[:,:,:3],q.pair[...,None],-1)>
             np.take_along_axis(logits[:,:,:3],q.rival[...,None],-1))
    mass = q.p
    mean = lambda v:mass@np.asarray(v).reshape(len(mass),-1).mean(1)
    def F(v):
        return .5*np.einsum('nki,ni->nk',v[:,0]-v[:,1],read)
    def G(v):
        t = F(v)
        return t[:,1]-t[:,0]
    y = F(act)
    g0,g1 = y[:,1]-y[:,0],y[:,3]-y[:,2]
    d0,d1 = (l[:,0]-l[:,1])/2,(h[:,0]-h[:,1])/2
    small = np.minimum(abs(d0),abs(d1))
    e0 = d0-np.sign(d0)*small
    e1 = d1-np.sign(d1)*small
    lost = g0-G((p[:,:,:2]-ORDER[:,:,None,:]*(e0@r.T)[:,None,None]).clip(min=0))
    found = G((p[:,:,2:]-ORDER[:,:,None,:]*(e1@r.T)[:,None,None]).clip(min=0))-g1
    row = dict(D=mass@(g0-g1),G0=mass@g0,G1=mass@g1,absF=mean(abs(y)),erase=mass@(lost+found),
               lost=mass@lost,found=mass@found,six=mean(good[:,:,:3].all((1,2))),
               pair=mean(pairs.all((1,2))),old6=mean(good[:,:,:3]),LL=mean(good[:,:,0]),
               LH=mean(good[:,:,1]),HL=mean(good[:,:,2]),HH=mean(good[:,:,3]),
               HLold2=mean(choices[:,:,2]==q.order[:,::-1]),tied=mean((logits==logits.max(-1,keepdims=True)).sum(-1)>1),
               highOn=mean(h[:,:,j]>0),lowOn=mean(l[:,:,j]>0))
    # Replace only the selected source's messages using the matching low donor.
    delta = (l[:,:,j:j+1]-h[:,:,j:j+1])*r[:,j]
    shift = np.zeros_like(h)
    shift[:,:,I] = delta[:,:,I]
    all_shift = (h-l).clip(min=0)@(-r).clip(min=0).T
    shut = p[:,:,2]<=0
    def opened(d):
        return shut & (p[:,:,2]+d>0)
    def share(d):
        return mean(opened(d)@wt)
    # A sender with nonpositive input cannot increase when the ninth token rises.
    all_v = share(all_shift)
    other = share(all_shift-shift.clip(min=0)) if a[j]>0 else all_v
    row.update(V=share(shift),nV=mean(opened(shift)[:,:,I]),otherV=other,
               allV=all_v,sourceV=share(delta),baseOff=mean(shut@wt),
               focusOff=mean(shut[:,:,I]),fullOff=mean(shut[:,:,I].all(-1)))
    ph = p[:,:,2:]
    pa = ((abs(e0)[:,None]+ORDER*e0[:,None])@r.T)[:,:,None]
    pm = pa[:,::-1]
    plus,minus = ph+pa,ph+pm
    intact = G(plus.clip(min=0))-G(minus.clip(min=0))
    row['L'] = .5*(mass@intact)
    def changed(tag,d):
        offset = d[:,:,None]
        gap = G((plus+offset).clip(min=0))-G((minus+offset).clip(min=0))
        row['J'+tag] = .5*(mass@(gap-intact))
    changed('',shift)
    vb = np.zeros_like(h)
    vb[:,:,B] = (l[:,:,u:u+1]-h[:,:,u:u+1])*r[B,u]
    row['Vauto'] = share(vb)
    if detail:
        changed('auto',vb)
        changed('all',all_shift)
        vf = np.zeros_like(h)
        vf[:,:,J] = delta[:,:,J]
        row['Vsham'] = share(vf)
        changed('sham',vf)
        z = (ph+shift[:,:,None]).clip(min=0)
        new = z@o.T
        hit = compare(new,q.y[:,:,2:])
        row.update(zGain=mass@(G(z)-g1),HLloss=mean(good[:,:,2].astype(float)-hit[:,:,0]),
                   HHloss=mean(good[:,:,3].astype(float)-hit[:,:,1]),zSwitch=mean(new.argmax(-1)!=choices[:,:,2:]))
    return row


def make(seed=1710000,n=1024,m=4096):
    return Panel(n,seed),np.random.default_rng(seed+2).normal(size=(m,10))


def analyse(w,ix,panel,ref=None):
    q,x = panel
    metrics = probe(w,ix,q)
    acc,picks = choice(w,x,ref)
    return {**metrics,**acc},picks


if __name__=='__main__':
    import time
    w = zoo(2,1048576)
    ix = np.r_[15,0,3,6,10,11,8,12]
    print('s2 prior',strength(w,ix))
    print('s2 probes fresh dev',analyse(w,ix,make(PILOT+32,4096,16384))[0])
    panel = make(PILOT+33,int(sys.argv[1]),int(sys.argv[2]))
    s = time.process_time()
    for i,v in enumerate(previous()[:,7]):
        out,_ = analyse(v,ix,panel)
        assert np.isfinite(list(out.values())).all()
    print('64 states CPU',time.process_time()-s,'N metrics',len(out))
