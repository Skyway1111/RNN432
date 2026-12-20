"""A sign readout with known accuracy and exact conditional law. No simulated truth."""
from additional import *
from variants import add

def signed_cuts(v):
    cuts=design(v,4,2,'near')
    # Move one internal knot to zero wherever X straddles it. Keep both pieces and prices.
    knots=cuts[:,4:].reshape(-1,3,2,5)
    for t0 in (plane for row in knots for plane in row):
        if t0[0,0]<0<t0[-1,-1]:
            inner=np.r_[t0[0,1:],t0[1,1:4]]
            t0[t0==inner[np.argmin(abs(inner))]]=0.
    assert (np.diff(knots,axis=-1)>0).all()
    assert np.shares_memory(knots,cuts) and (knots==0).any()
    return cuts

def nulls():
    c,x,names,q=rules()
    names,q=add(names,q)
    # Scores -x_9 at 0, +x_9 at 9 and -|x_9| elsewhere. Strict winner almost surely.
    w=np.zeros(432)
    w[:2]=[1,-1]
    out=w[272:].reshape(10,16)
    out[:,:2]=[-1,-1]
    out[0,:2]=[-1,1]
    out[9,:2]=[1,-1]
    p_negative_second=11/1024
    target=(1-p_negative_second)/10+(.5-p_negative_second/10)/9
    labels=LABELS
    # R=0, so only the final input and the target index matter. Six pattern classes.
    u=PLACES
    group=3*(u[:,2]==9)+(u[:,0]==0)+2*(u[:,1]==0)
    reps=np.array([u[group==i][0] for i in range(6)])
    v=np.column_stack([np.tile(reps,(len(c),1)),np.repeat(c[:,3:],6,0)])
    p=individual(w,v)[0].reshape(len(c),6,7,3)[:,group]
    i=np.array([0,24,81,134,159,264,404,416,516])
    directp,_=forecast(w,c[i])
    print('sign readout exhaustive check max',np.abs(directp-p[i]).max())
    np.testing.assert_allclose(directp,p[i],rtol=0,atol=1e-11)
    cuts=signed_cuts(v)
    signed=np.zeros((len(v),7,3))
    work=np.zeros((len(v),4))
    LIB.pair(ptr(w),len(v),ptr(v),ptr(cuts),4,2,6,ptr(signed),ptr(work))
    signed=signed.reshape(len(c),6,7,3)[:,group]
    e=edges(c)
    mass=-np.diff(e)/e[:,0:1]
    pos=np.diff(np.minimum(e,.5))/np.diff(e)
    lo=np.minimum(1,.5/x[:,0])
    neg=np.where(u[None,:,2,None]==9,1-pos[:,None,:],((x[:,0]<.5)+6*lo)[:,None,None]/7)
    truth=(labels[None]==9)*(1-neg)+(labels[None]==0)*neg
    a=(p.mean((1,2))*mass).sum(1)
    g=(truth.mean(1)*mass).sum(1)
    const=(mass*(labels==0).mean(0)).sum(1)
    p0=forecast(np.zeros(432),c[i[:2]])[0]
    np.testing.assert_allclose(p0,np.broadcast_to((labels==0)[None,:,None,:],p0.shape),atol=1e-13)
    valid=[names.index(n) for n in ['base','R','T','RT','sparse','negative','positive','F','degree5','degree7']]
    np.testing.assert_allclose(q[valid]@const,.1,atol=1e-13)
    print('sign readout truth',target,'all-zero truth',.1)
    print('Sign model: forecast - physical, physical - true, zero network constant error')
    for name,r in zip(names,q):
        print(name,*(f'{v:.10g}' for v in (r@(a-g),r@g-target,r@const-.1)))
    print('Analytic sign law maximum probability error by U sign',*[np.max(abs(a[k]-g[k])) for k in (x[:,0]<.5,x[:,0]>.5)])
    np.testing.assert_allclose(a[x[:,0]>.5],g[x[:,0]>.5],atol=2e-12)
    fixed=(signed.mean((1,2))*mass).sum(1)
    print('With an exact X sign knot, max conditional error',abs(fixed-g).max())
    np.testing.assert_allclose(fixed,g,atol=2e-12,rtol=0)

if __name__=='__main__': nulls()
