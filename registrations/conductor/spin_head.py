from spin_dev import *
def head(v,check=False):
    # readout-only descent and analytically computed alternatives
    body=v.reshape(-1,432).astype('f').astype(float)
    body[:,272:]=0
    m,S,C,D,O=(y.numpy() for y in state(t.from_numpy(body),16,10,order=2))
    cov=S+m[:,:,None]*m[:,None]
    _,_,a,b=field.terms(10)
    def centerT(x):return x-x.mean(1,keepdims=True)
    g=centerT(a*C+b*(12/11)*D)
    vO=.09*np.diagonal(cov,axis1=-2,axis2=-1)[:,None]/1024
    def grads(O):return g-centerT(O)@cov/10
    def weights(O):
        w=body.copy();w[:,272:]=O.reshape(len(w),-1)
        return w.reshape(v.shape)
    if check:
        for z in [0.,.1]:
            test=np.random.default_rng(81).normal(size=O.shape)*z
            f=descent(weights(test).reshape(-1,432),(16,10),order=2)
            np.testing.assert_allclose(grads(test),f[:,272:].reshape(test.shape),atol=5e-14)
    mom=u=0
    hold=[]
    for j,rate in enumerate(rates(16,1024,stages[-1]),1):
        force=grads(O)
        mom=.9*mom+.1*force;u=.999*u+.001*(force**2+vO)
        O=O*(1-.001*rate)+rate*(mom/(1-.9**j))/(np.sqrt(u/(1-.999**j))+1e-8)
        if j in stages:hold.append(weights(O))
    return dict(head=np.stack(hold,2),plain=weights(g),whiten=weights(g@np.linalg.pinv(cov,rcond=1e-8)),linear=weights(centerT(C)))
def alt_choices(v,x):
    r=v.reshape(-1,432)
    return np.stack([sample_new(p,x) for p in r]).reshape(*v.shape[:-1],-1).astype('i1')
def pilot_head(s):
    q=dict(np.load(rot/f'spin-{s}.npz'))
    v=q['v'];x=panelset(866641)[:2048]
    zz=head(v,True)
    np.testing.assert_allclose(zz['head'][:,:,0,272:],q['new'][:,:,0,272:],atol=1e-15)
    z={k:alt_choices(w,x) for k,w in zz.items()}
    w=q['new'][:,:,-1].copy();w[:,:,:272]=v[:,:,:272]
    z['onlyO']=alt_choices(w,x)
    for key in ['a','b']:
        w=q[key][:,:,-1].copy()
        w[:,:,:272]=v[:,:,:272].astype('f')
        z[key+'onlyO']=alt_choices(w,x)
    return dict(**z,full=q['choices'][2,:,:,-1],real=q['choices'][0,:,:,-1],repeat=q['choices'][1,:,:,-1])
def show_dev():
    tic=process_time()
    q=[pilot_head(s) for s in dev]
    x=panelset(866641)[:2048]
    out={k:np.stack([w[k] for w in q]) for k in q[0]}
    truth=out['real'][:,:,1:3]
    odd=truth[:,:,0]!=truth[:,:,1]
    print('CPU',process_time()-tic,'frac changed',odd.mean())
    for k,y in out.items():
        if k=='head':y=y[:,:,:,-1]
        yp=y[:,:,1:3]
        exact=yp==truth
        stats=hits(y,x,dev)
        print(k,np.round([exact.mean(),exact.all(2)[odd].mean(),(yp[:,:,0]!=yp[:,:,1]).mean(),direction(stats,1).mean(),direction(stats,3).mean()],5))
if __name__=='__main__':show_dev()
