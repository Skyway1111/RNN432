from pulse_effect import *
from scipy.special import ndtr
from functools import cache
from experiments.reversal import advance
times=np.array([1,4,8,16,32,64])
def batch_panel(size,seed,k):
    return np.random.default_rng(seed+size[1]).standard_normal((k,size[1]))
def pair_features(w,x):
    h,p=field.states(w,x)
    o=h[-1]@w.Wo.T
    ij=(-o).argsort(axis=1,kind='stable')[:,:2]
    I=np.arange(len(x))
    gap=o[I,ij[:,0]]-o[I,ij[:,1]]
    r=np.eye(o.shape[1])[ij[:,0]]-np.eye(o.shape[1])[ij[:,1]]
    u=field.backward(w,h,r)
    a=np.einsum('mti,mt->mi',u,x)
    R=u.swapaxes(1,2)@h[:-1].swapaxes(0,1)
    M=r[:,:,None]*h[-1,:,None,:]
    J=np.concatenate([a,R.reshape(len(x),-1),M.reshape(len(x),-1)],axis=1)
    return gap,ij,J

def crossing_probability(delta,var,ij):
    good=var>1e-24
    value=ndtr(-delta/np.sqrt(np.maximum(var,1e-24)))
    return np.where(good,value,(delta<0)|((delta==0)&(ij[:,0,None]>ij[:,1,None])))
def signal(a,u,noise):
    prior=noise/(19-.5*a)
    binid=np.floor(np.log10(np.maximum(a,1e-6)))
    ratio=np.zeros_like(a)
    for k in np.unique(binid):
        sel=binid==k
        observed=u[sel]@u[sel]
        ratio[sel]=np.clip(1-prior[sel].sum()/max(observed,1.e-30),0,1)
    return ratio
def labels(w,x,ij):
    z=advance(w,np.zeros((len(x),len(w.Wi))),x)@w.Wo.T
    a=z[np.arange(len(x)),ij[:,0]]
    b=z[np.arange(len(x)),ij[:,1]]
    rise=(a<b)|((a==b)&(ij[:,1]<ij[:,0]))
    return np.stack([rise,z.argmax(1)!=ij[:,0],z.argmax(1)==ij[:,1],a==b],1)
def predict_choices(f,state,size,x,r=1.,B=1024,verify=False):
    d,n=size
    p,m,v=state
    sc,lam,U=f['sc'],f['lam'].clip(0),f['Q']
    g=f['grad']
    c=f['noise']
    w=field.unpack(p,d,n)
    gap,ij,J=pair_features(w,x)
    if verify:
        _,deriv=response.jacobian(w,x[:64])
        i=np.arange(len(deriv))
        np.testing.assert_allclose(J[:64],deriv[i,ij[i,0]]-deriv[i,ij[i,1]],atol=1e-12)
    Q=(J*sc)@U
    Q2=Q*Q
    pp=(p/sc)@U
    u=(m*sc)@U
    eta=f['eta']*r
    h=response.transfer(lam,d,AGE,times)
    if r!=1:
        h=transfer_alt(lam,eta)
    if verify:np.testing.assert_allclose(h,transfer_alt(lam,f['eta']),atol=1e-14)
    h0=h[:,0];hg=h[:,1];hw=h[:,2]
    cov=variance(lam,eta)[times-1]
    cf=lam/1024
    noise=c*1024/B;simple=lam/B
    a=f['eta'][0]*lam
    fraction=signal(a,u,cf)
    vel=-.5*a*u
    mix=vel+fraction*(u-vel)
    hard=np.where(a<.01,u,vel)
    w0=h0*u+hw*pp
    err=.5*a*cf
    base=gap[:,None]
    constant=np.ones_like(w0)
    def guess(g,var):
        return crossing_probability(base+Q@(w0+hg*g).T,Q2@var.T,ij)
    def no_drift(var):
        return crossing_probability(base,Q2@var.T,ij)
    out={
        'empirical':guess(g,cov*noise),
        'known':guess(g,cov*simple),
        'copy':guess(0,cov*simple),
        'stationary':guess(vel,cov*simple+hg**2*err),
        'blend':guess(mix,cov*simple+hg**2*err),
        'cut':guess(hard,cov*simple+hg**2*err),
        'no-delay':guess(0,cov*simple+hg**2*err),
        'noise':no_drift(cov*simple+hg**2*err),
        'future':no_drift(cov*simple),
        'norm':no_drift(constant*(eta[0]/B)),
        'fixed':guess(g,0*cov),
        'copyfix':guess(0,0*cov),
        'zero':np.zeros((len(gap),len(times))),
    }
    return ij,gap,np.stack(list(out.values())),tuple(out)
def transfer_alt(lam,eta):
    k=np.eye(3)[:,:,None]
    m,g,p=k
    x=np.zeros((3,len(lam)))
    rows=[]
    for i,rate in enumerate(eta,1):
        m=.9*m+.1*(g+lam*x)
        x=x-rate*(m/(1-.9**(AGE+i))+.001*(p+x))
        if i in times:rows.append(x.copy())
    return np.stack(rows)
def decisions(a,size,x,ij,r=1.,B=1024):
    pair={(1.,1024):(0,2),(.5,1024):(3,5),(1.,256):(6,7),(1.,4096):(8,9)}
    return np.stack([np.stack([labels(field.unpack(a[t-1,i],*size),x,ij) for t in times],axis=1) for i in pair[r,B]])
def metrics(p,q):
    # q 2 × cases × 6 × 4
    exact=q[...,0].mean(0)
    whole=q[...,1].mean(0)
    other=np.logical_xor(q[0,...,0],q[1,...,0])
    var=2*p*(1-p)
    brier=lambda v,k:(v**2-2*v*k+k).mean(1)
    return np.stack([p.mean(1),np.broadcast_to(exact.mean(0),p.shape[::2]),brier(p,exact),brier(p,whole),
                     var.mean(1),np.broadcast_to(other.mean(0),p.shape[::2]),brier(var,other)],2)
def demo(s,size):
    v=np.load(outdir/f'test{s}_{size[0]}.npz')
    state=np.load(datafile(s,size))['states'][ages.index(AGE)]
    x=batch_panel(size,867870,2048)
    ij,gap,p,labels1=predict_choices(v,state,size,x,verify=True)
    q=decisions(v['a'],size,x,ij)
    return labels1,metrics(p,q),p,q,gap
def show():
    tic=process_time()
    for size in sizes[::-1]:
        vals=[demo(s,size) for s in cohort[:12]]
        z=np.stack([row[1] for row in vals])
        print(size,'cpu',process_time()-tic,flush=True)
        for t in [0,1,3,5]:
            print('step',times[t],'pred observed Brier true pair, Brier true change, disagreement forecast actual brier')
            for k,m in zip(vals[0][0],z.mean(0)[:,t,:]):print(k,m.round(5))
if __name__=='__main__':show()
