"""Approximate the conditional innovation law before averaging over displacements."""
from closure import *
from az import response


@cache
def lut():
    x,w = roots_genlaguerre(40,.5)
    w /= np.sqrt(np.pi)/2
    b = np.arange(24577)[:,None]*(np.sqrt(x)/1024)
    iid = 2*(np.logaddexp(b/2,-b/2)-np.log(2)) @ w
    b[0]=1e-10
    pair = (b/np.tanh(b)-1)@w
    return np.ascontiguousarray(np.stack([iid,pair],axis=1))


@cache
def kernel4(correct=False):
    return kernel(__file__,'motion',(INT,INT,INT,F64,F64,F64,F64,F64),'-march=native','-ffast-math','-DPUSH' if correct else '-UPUSH')


def predict_mc(states,seed,arms=RULES,reps=48,block=48,correction=None):
    opts = settings(arms)
    opt = np.tile(opts,(len(states),1))
    src = np.repeat(states,len(arms),axis=0)
    th,m,v = centers.pack(src,AGE)
    A,B,l,c = centers.coord(th)
    st = np.zeros((len(src),reps,4))
    st[:,:,:2] = c[:,None]-[1,-1]
    rng = np.random.default_rng(seed)
    rates = response.rates(2,AGE,TAPS[-1])
    raw = np.zeros((len(src),10))
    tally = np.zeros_like(raw)
    k,t = 0,0

    def moment(theta,J,F,Q,D,eta,opts,feedback=True):
        a,b,_,_ = centers.coord(theta)
        S = a+b
        N = J[:,4:]
        M = (N*D[:,None])@N.transpose(0,2,1)
        L = np.linalg.solve(M,N*D[:,None]).transpose(0,2,1)
        if t==0:
            st[:,:,2:] = -(m[:,None]@L)
        cov = (Q-F[:,:,None]*F[:,None])/1024
        def base(k):
            u = J.copy()
            u[:,4:] *= np.sqrt(k)[:,:,None]
            u[:,:4] *= np.sqrt(np.where((k==2).all(1),2.,1.))[:,None,None]
            return u
        G = base(opts[:,:2]) @ L
        C = G.transpose(0,2,1)@cov@G
        Jv = base(opts[:,2:4])
        V = (Jv*(cov@Jv)).sum(1)
        K = M*eta[:,None,None]
        upper = lambda x:x[:,[0,0,1],[0,1,1]]
        setup = np.ascontiguousarray(np.column_stack((S,S*centers.H0,upper(K),upper(C),opts[:,:4])))
        if correction is not None:
            setup=correction(setup,theta,J,F,D,L)
        # Shared Gaussian coordinates across arms, independent by start and replicate.
        eps = rng.normal(size=(len(states),reps,k,2))
        raw.fill(0)
        kernel4(correction is not None)(k,len(src),reps,lut(),setup,np.repeat(eps,len(arms),axis=0),st,raw)
        raw[:] /= reps*k
        V += (N*N*raw[:,3:5,None]).sum(1)
        return L,raw[:,[0,1,1,2]].reshape(-1,2,2),V

    out = []
    decay = np.cumprod(1-.001*rates[None]*opts[:,6:7],axis=1)
    with patch.object(centers,'covariance',moment):
        for stop in TAPS:
            count = 0
            tally.fill(0)
            while t<stop:
                k = min(block,stop-t,max(1,t//4) if t<32 else block)
                eta = opt[:,6]*rates[t:t+k].mean()
                slope,vnext,e,mean,L,N = centers.field(th,v,eta,opt)
                if t==0:
                    u = m*centers.FREQUENCY/(np.sqrt(v)+1.e-8)
                    q = (L@(np.array([1.,-1.])-c)[:,:,None])[...,0]
                    th += q-9*eta[:,None]*(u-(L@N@u[:,:,None])[...,0])
                th += k*eta[:,None]*slope
                old = .999**k*(1-.999**(AGE+t))/(1-.999**(AGE+t+k))
                v = v*old+vnext*(1-old)
                tally += raw*k
                count += k
                t += k
            assert np.isfinite(th).all() and np.isfinite(tally).all() and np.min(centers.coord(th)[2])>0
            out.append((centers.expand(src[:,0],th,np.tile(decay[:,t-1],len(states))),v.copy(),tally/count))
    w,vt,d = [np.stack(q,axis=1) for q in zip(*out)]
    def shape(q):
        return q.reshape(len(states),len(arms),*q.shape[1:])
    extra=dict(delta=shape(d[:,:,7:9])) if correction is not None else {}
    return dict(**extra,w=shape(w),error=shape(d[:,:,5:7]/(4*np.pi)),center2=shape(d[:,:,[0,2]]),
                v=shape(vt),clip=shape(d[:,:,9]))


if __name__=='__main__':
    n = int(sys.argv[1])
    starts = np.stack([next(overlap.checkpoints(DEV+800+i,[AGE])) for i in range(n)])
    keep = [i for i,s in enumerate(starts) if overlap.eligible(s[0])]
    print('n',len(keep),'time',process_time())
    f = predict_mc(starts[keep],DEV+777)
    print('predicted CPU',process_time(),'clamp',f['clip'].max(), 'floor',FLOOR)
    q = [fork(starts[i],[DEV+800+i,1]) for i in keep]
    real = np.stack([measures(a)['error'][:,-1] for a,snap in q])
    w = np.stack([snap[:,-1,0] for a,snap in q])
    d0 = overlap.widths(starts[keep,0],32)[:,None]
    for i,name in enumerate(RULES):
        v = [w[:,i],f['w'][:,i,-1]]
        error = [real[:,i],f['error'][:,i,-1]]
        print(name,np.round(1e6*np.mean(error,1)).astype(int).ravel(),
              np.round([overlap.solve(t)['margin'].sum(1).mean() for t in v],2),
              np.round([(overlap.widths(t,32)-d0[:,0]).mean() for t in v],4))
    print('CPU',process_time())
