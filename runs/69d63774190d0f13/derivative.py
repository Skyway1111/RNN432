"""Audit the scalar derivative by two-sided finite changes along an ordinary path."""
from scipy.special import expit, logsumexp
from clock import *

def values(w,x,j):
    a,r,o=split(w.astype(float))
    x=x.astype(float)
    h=np.zeros((len(x),16))
    for v in x.T:
        h=np.maximum(0,h@r.T+v[:,None]*a)
    z=h@o.T
    b=z[:,9]-logsumexp(z[:,:9],axis=1)
    H=x[:,9]>x[:,:9].max(1)
    I=(x[:,:9]>x[:,9,None]).sum(1)==1
    lost=z.argmax(1)!=9
    return h[:,j],b,H,I,lost

def check(state,key):
    n=len(state)
    c=Observe(n)
    c.reset(state,T0,key)
    j=address(state[:,0].astype(float))[0]
    f=np.arange(n),416+j
    m=state[:,1][f].astype(float)[:,None]
    v=state[:,2][f].astype(float)[:,None]
    delta=np.zeros((n,3))
    u=np.array([[-.0001,0,.0001]])
    maxerr=0
    for l in range(128):
        before=c.w.cpu().numpy()[:,0]
        c.advance(1)
        x=c.x.cpu().numpy()
        raw=source(c.slot,c.x,gpu(before[:,None].copy()),c.mode,c.index)[:,0].cpu().numpy()
        g=[]
        for i in range(n):
            h,b,H,I,lost=values(before[i],x[i],j[i])
            p=expit(b)
            check0=np.array([(h*p*H).mean(),(h*h*p*(1-p)).mean()])
            maxerr=max(maxerr,abs(check0-raw[i]).max())
            val=h[:,None]*(expit(b[:,None]+h[:,None]*delta[i])-I[:,None])*(1-H[:,None]*u)
            g.append(val.mean(0))
        g=np.stack(g)
        m=.9*m+.1*g
        v=.999*v+.001*g**2
        lr=rate(T0+l)
        z=lr*m/(np.sqrt(v)+1e-8)
        delta=(1-lr*.001)*delta-(z-z[:,1:2])
    finite=(delta[:,2]-delta[:,0])/.0002
    actual=c.b.cpu().numpy()[:,0]
    print('128-step finite derivative',np.c_[actual,finite],
          'max abs',abs(actual-finite).max(),'max g/curv',maxerr)
    np.testing.assert_allclose(actual,finite,atol=3e-4,rtol=.005)
    e=Dose(n,ARMS)
    dose=np.broadcast_to(np.linspace(0,.8,len(ARMS)),(n,len(ARMS))).copy()
    dose[:,0]=0
    e.pre(state,j,dose,key+1)
    xx=th.randn(n,B,10,device='cuda')
    out=source(e.slot,xx,e.w,e.mode,e.index).cpu().numpy()
    loss=[]
    for i in range(n):
        h,b,H,I,lost=values(state[i,0],xx[i].cpu().numpy(),j[i])
        p=expit(b)
        g=h*(p-I)
        masks=[None,H,np.roll(H,512),I,H|I,H&(p<.01),H&lost,H&(p>=.01)&lost,H&~lost]
        ref=np.array([g[masks[k]].sum()/B for k in MODES])
        loss.append(abs(out[i,:,0]-ref).max())
    print('dose selected gradients versus CPU',max(loss))
    assert max(loss)<1e-4
    z=e.run(state,j,dose,key+2)
    assert np.isfinite(z['w']).all()
    print('dose matched norms and shape',z['err'].max(),z['w'].shape)
    assert z['err'].max()<1e-5
    native=Trainer(n)
    native.reset(state,AGE,key+2)
    native.advance(GRID[-1])
    np.testing.assert_array_equal(native.state()[:,0,0],z['w'][:,-1,0])
    print('dose native exact, including untreated release')
    usage()

if __name__=='__main__':
    if sys.argv[1]=='dev':
        check(read('dev0_131072')['s'][:6],DEV+550)
    else:
        check(read('past0')['s'][:8],START+7500)
