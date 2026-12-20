"""Diagnostics only. Evaluate the projected state on the actual independent latent inputs."""
from score import fmt
from bench import *
from scipy.special import roots_legendre

JTEST=4
NCTX=64
REPS=96
NAMES=('s4','pair','collapsed')
ROLES=('other leader','fourth','earlier lower','later lower')
quadrature=roots_legendre(48)

def normalize(cuts):
    d=np.diff(cuts)
    n,w=quadrature
    x=cuts[:-1,None]+.5*(n+1)*d[:,None]
    prob=w*np.exp(-x*x*.5)
    prob/=prob.sum(1,keepdims=True)
    means=(prob*x).sum(1)
    sd=np.sqrt((prob*(x-means[:,None])**2).sum(1))
    return means,sd

def reconstruct(c,free):
    i,j,k=map(int,c[:3])
    q=np.repeat(free_slots(c[None,:])[0],3)
    labels=np.tile([j,k,i],7)
    slots=np.zeros((21,10),bool)
    slots[:,[i,j]]=True
    slots[np.arange(21),q]=True
    where=np.nonzero(~slots)[1].reshape(21,7)
    seq=np.empty((21,REPS,10))
    seq[:,:,[i,j]]=c[3:5]
    seq[np.arange(21),:,q]=c[5]
    seq.transpose(0,2,1)[~slots]=free.transpose(0,2,1).reshape(-1,REPS)
    ranked=np.argsort(-seq,axis=-1)
    assert (ranked[:,:,1]==labels[:,None]).all() and (ranked[:,:,3]==q[:,None]).all()
    assert (ranked[:,:,:3].max(-1)==k).all()
    end=np.minimum(q,min(i,j))
    roles=np.full((21,10),3)
    roles[np.arange(10)<end[:,None]]=2
    roles[np.arange(21),q]=1
    roles[:,[i,j,k]]=0
    roles[np.arange(21),labels]=-1
    return seq,labels,roles,end,np.argmax(where==k,1)

def basis(c,x,end,pos,base):
    knots=design(c[None],4,1,'equal')[0] if base else design(c[None],4,2,'near')[0]
    idx=np.sign(x[:,:,:]).astype(int)
    def loc(z,v):
        mu,sd=normalize(z)
        i=np.searchsorted(z[1:-1],v)
        return i,(v-mu[i])/sd[i]
    bins,t=loc(knots[0],x)
    part=np.zeros((21,REPS),int)
    for b in range(3):
        if base: z=knots[4+b]
        else: z=np.r_[knots[4+2*b],knots[5+2*b,1:]]
        sel=np.arange(b,21,3)
        i,a=loc(z,x[sel,:,pos[sel]])
        bins[sel,:,pos[sel]]=i%4
        t[sel,:,pos[sel]]=a
        part[sel]=i//4
    first=(idx>0)&(np.arange(7)<end[:,None,None])
    group=np.where(first.any(-1)&(end[:,None]>=2)&(c[5]>0)&(not base),first.argmax(-1)+1,0)
    code=(np.arange(21)[:,None]*7+group)*2+part
    q=np.zeros((21*REPS,57))
    q[:,0]=1.
    row=np.arange(len(q))[:,None]
    j=1+8*np.arange(7)+2*bins.reshape(-1,7)
    q[row,j]=1.
    q[row,j+1]=t.reshape(-1,7)
    return q,code.ravel()

def terminal(coef,q,code,pos,collapse=False):
    # Grouping avoids materializing a [number of draws,16,57] tensor.
    h=np.empty((len(q),16))
    order=np.argsort(code)
    a=coef.reshape(-1,16,57)
    indices,bounds=np.unique(code[order],return_index=True)
    if collapse:
        cells=np.unique(indices//2)
        for ind in cells:
            j=ind//7
            rho=(.75,.5,.25)[j%3]
            z=a[2*ind:2*ind+2]
            m=rho*z[0]+(1-rho)*z[1]
            column=1+8*pos[j]
            z[:,:,1:column]=m[:,1:column]
            z[:,:,column+8:]=m[:,column+8:]
    for ix,rows in zip(indices,np.split(order,bounds[1:])):
        h[rows]=q[rows]@a[ix].T
    assert np.isfinite(h).all()
    return h.reshape(21,REPS,16)

def signs(z,y):
    m=np.take_along_axis(z,y[:,None,None],axis=2)-z
    return (m>0)|((m==0)&(np.arange(10)>=y[:,None,None])),m

def case(w,c,g):
    ctx=c[None]
    sizes=np.full((1,3),REPS,np.int32)
    x=inputs(ctx,sizes,g).reshape(21,REPS,7)
    seq,y,role,end,pos=reconstruct(c,x)
    h=np.zeros((21*REPS,16))
    A,R,O=w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16)
    for a in seq.reshape(-1,10).T:
        h=np.maximum(0,h@R.T+a[:,None]*A)
    raw=h.reshape(21,REPS,16)@O.T
    win=raw.argmax(-1)
    ok=win==y[:,None]
    real,margin=signs(raw,y)
    assert np.array_equal(real.all(-1),ok)
    p0,_,_,_,co0=paired(w,ctx,True,True)
    p1,_,p2,_,co1=paired(w,ctx,True,False)
    q0,q1=[basis(c,x,end,pos,b) for b in (True,False)]
    mass=np.tile(masses(ctx)[0,0],7)
    measured=np.stack([mass@v.mean(1) for v in np.split(ok,2,axis=1)])
    stats=[]
    summary=[]
    crosses=[]
    for e,p in enumerate((p0,p1,p2)):
        h=terminal(co0 if e==0 else co1,*(q0 if e==0 else q1),pos,collapse=e==2)
        z=h@O.T
        pred=z.argmax(-1)
        event=pred==y[:,None]
        correct,projected=signs(z,y)
        assert np.array_equal(correct.all(-1),event)
        approx=np.stack([mass@v.mean(1) for v in np.split(event,2,axis=1)])
        goal=cond(p,ctx)[0]
        estimate=goal-measured
        state=approx-measured
        closure=goal-approx
        def rate(v): return mass@v.mean(1)
        if e==0: orig=event
        stats.append([rate(event&~ok),rate(~event&ok),rate(pred!=win),rate((orig!=ok)&(event==ok)),
                      rate((orig==ok)&(event!=ok)),rate((h < -1e-10).mean(2)),goal,measured.mean(),
                      approx.mean(),estimate.prod(),state.prod(),closure.prod(),estimate.prod()-state.prod()-closure.prod()])
        roles=[]
        for r in range(4):
            m=(role==r)[:,None,:]
            def count(v): return rate((v*m).sum(-1))
            roles.append([mass@(role==r).sum(1),count(~real),count(~correct),count(correct&~real),
                          count(~correct&real),count(abs(projected-margin)),count(abs(margin)),
                          count((pred[:,:,None]==np.arange(10))&ok[:,:,None]),
                          count((win[:,:,None]==np.arange(10))&event[:,:,None])])
        summary.append(roles)
        crosses.append((goal,measured.mean(),approx.mean()))
    return np.array(stats),np.array(summary),np.array(crosses)

def run(quick=False):
    start=time.perf_counter()
    features=[]
    for b,j,s,w,c in cases(quick):
        if j>=JTEST: continue
        gen=rng(5450650 if quick else 5456000+b,j,s)
        for cc in c[:3 if quick else NCTX]:
            a,d,e=case(w,cc,gen)
            features.append((cc,a,d,e))
        if j==JTEST-1 and s: print(NETS[b],len(features),'contexts',round(time.perf_counter()-start,2))
    ctx,accuracy,sign,masses=[np.stack(z) for z in zip(*features)]
    if quick:
        print('margins smoke',ctx.shape,accuracy.shape,sign.shape,fmt(accuracy.mean(0)))
        return
    out=dict(ctx=ctx,acc=accuracy,sign=sign)
    np.savez_compressed(TMP/'margins.npz',**{k:v.astype('f4') for k,v in out.items()})
    report(**out)

def report(ctx,acc,sign):
    ctx=ctx.reshape(6,JTEST,2,NCTX,6)
    acc=acc.reshape(6,JTEST,2,NCTX,3,-1)
    sign=sign.reshape(6,JTEST,2,NCTX,3,4,-1)
    print('Projection diagnostic only. Physical decisions',ctx.size//6*21*REPS,'on first',JTEST,'directions, first',NCTX,'contexts, PCG64 5456000+b,j,s')
    print('FP FN all_argmax_disagree rescued_vs_s4 harmed_vs_s4 negative_hidden analytic_p true_p projected_state_p MSE_total MSE_state MSE_comparison cross (two independent draw halves).')
    for s,sigma in enumerate(SCALES):
        a=ctx[:,:,s]
        k=a[...,2]
        for name,subset in [('all',k>0),('k2-6',k<=6),('k7-8',(k==7)|(k==8)),('k9',k==9),('early-signs',(a[...,:2].min(-1)>=2)&(a[...,5]>0))]:
            for e,kind in enumerate(NAMES):
                z=acc[:,:,s,:,e][subset]
                print(sigma,name,len(z),kind,fmt(z.mean(0)))
        print('Per rival: expected count, true and projected loss rates, false favorable and unfavorable sign rates, normalized L1 margin error, contribution to runner-up FN and FP per choice.')
        for r,role in enumerate(ROLES):
            for e,kind in enumerate(NAMES):
                v=sign[:,:,s,:,e,r].mean((0,1,2))
                print(sigma,role,kind,fmt(np.r_[v[0],v[1:5]/v[0],v[5]/v[6],v[7:]]))
        for b,name in enumerate(NETS):
            v=acc[b,:,s].mean((0,1))
            print(sigma,name,'per-event false signs FP+FN s4/pair/collapsed',fmt(v[:,:2].sum(1)))
        freq=rng(5456200+s).multinomial(JTEST,np.full(JTEST,1/JTEST),size=(20000,6)).reshape(20000,-1)/(6*JTEST)
        rates=acc[:,:,s,:,:,:2].sum(-1).mean(2).reshape(6*JTEST,-1)
        boot=freq@rates
        print('Pointwise within-base noise bootstrap for event FP+FN pair/s4 and pair/collapsed')
        for k in (0,2):
            print(sigma,NAMES[k],fmt([rates[:,1].sum()/rates[:,k].sum(),*np.quantile(boot[:,1]/boot[:,k],[.025,.975])]))

if __name__=='__main__': run(len(sys.argv)>1)
