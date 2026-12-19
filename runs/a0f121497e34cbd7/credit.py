"""Decompose ordinary training pressure and the timing experiment from the unaltered 8192 cut."""
from report import *
from scipy.stats import spearmanr

TIMING = ('adj','far','pair')
LOCATION = ((8,9),(4,9),(7,8))
HORIZON = (1,64,512,2048,4096)
RATE = LR[CUT:CUT+max(HORIZON)].astype(float)


def examples(x,p,q):
    n = len(x)
    i = np.arange(n)
    j,k = x.argsort(1)[:,-2:].T
    hi,lo = x[i,k],x[i,j]
    z = np.empty_like(x)
    z[:,np.delete(np.arange(10),[p,q])] = x[x<lo[:,None]].reshape(n,8)
    z[:,p],z[:,q] = hi,lo
    inv = z.copy()
    inv[:,p],inv[:,q] = lo,hi
    return z,inv


def terms(w,x,idx,contrast):
    c,j,k,_ = idx
    a,r,o = w
    h,prob = field.states(w,x)
    y,m = x.argsort(1)[:,-2:].T
    eye = np.eye(10)
    adj = (prob-eye[y])[None]
    if contrast:
        adj = np.concatenate((adj,(eye[y]-eye[m])[None]*.5))
    G = field.backward(w,h,adj)[:,:,:,c]
    send = h[:-1][:,:,[c,j,k]].transpose(1,0,2)
    alluses = np.einsum('kbt,bts->kbs',G,send)
    direct = G[:,:,-1,None]*send[None,:,-1]
    if contrast:
        expected = .5*(o[y,c]-o[m,c])[:,None]*(h[-1,:,c]>0)[:,None]*h[-2][:,[c,j,k]]
        np.testing.assert_allclose(expected,direct[1],rtol=1e-10,atol=1e-12)
    return np.stack([alluses,direct],2)


def stock(w,x,idx):
    import torch as th
    from az import zoo
    th.set_num_threads(1)
    net = zoo.initialize(DEV).double()
    th.nn.utils.vector_to_parameters(th.tensor(field.pack(w)),net.parameters())
    u = th.tensor(x)
    true,maximum = u.argsort(1)[:,-2:].T
    y = th.eye(10,dtype=u.dtype)[true]
    mix = .5*(y+th.eye(10,dtype=u.dtype)[maximum])
    ref = []
    c,j,k,_ = idx
    for target in (y,mix):
        net.zero_grad()
        o = net[1](net[0](u[...,None])[1][0])
        th.nn.functional.cross_entropy(o,target).backward()
        ref.append(net[0].weight_hh_l0.grad[c,[c,j,k]].numpy().copy())
    got = terms(w,x,idx,True)[:,:,0].mean(1)
    err = abs(np.array([ref[0],ref[1]-ref[0]])-got)
    assert err.max()<1e-11
    return err.max()


def moments(w,ids,i,n,verify,repeat=False):
    # Each of 90 ordered pairs is equiprobable. Hold all other values across the two assignments.
    code = 2176962 if repeat else 2176960
    x = gaussian([code,i],n)
    g,grad,second,errs = [],[],[],[]
    for p,q in LOCATION:
        a,b,c = [],[],[]
        for z in examples(x,p,q):
            if verify:
                errs.append(stock(w,z[:128],ids))
            native,d = terms(w,z,ids,True)
            a.append(native.mean(0))
            b.append(d.mean(0))
            c.append(((2*native[:,0,None,:]+d)*d).mean(0))
        g.append(np.stack(a)/90)
        grad.append(np.stack(b)/90)
        second.append(np.stack(c)/90)
    samples = 0
    sm = sv = 0.
    rng = np.random.default_rng([code+1,i])
    for _ in range(4):
        z = rng.normal(size=(n,10))
        v = terms(w,z,ids,False)[0]
        samples += len(z)
        sm += v.sum(0)
        sv += (v**2).sum(0)
    return dict(mean=sm/samples,square=sv/samples,ce=np.stack(g),contrast=np.stack(grad),
                variance_shift=np.stack(second),audit=max(errs or [0.]))


def frozen(m,v,g,e2):
    """Expected moments on a stationary field. Nonlinearity of the Adam ratio is approximated."""
    k = np.arange(1,len(RATE)+1)[:,None,None]
    mu = g[None]+.9**k*(m-g)[None]
    batch = g*g+(e2-g*g)/1024
    var = batch[None]+.999**k*(v-batch)[None]
    if (var<0).any():
        raise ValueError('invalid second moment')
    step = RATE[:,None,None]/(1-.9**(k+CUT))*mu/(np.sqrt(var/(1-.999**(k+CUT)))+1e-8)
    decay = np.cumprod(1-.001*RATE)[:,None,None]
    change = decay*np.cumsum(step/decay,axis=0)
    return change[np.array(HORIZON)-1]


def predict(s,m,v):
    g,v0 = s['mean'][0],s['square'][0]
    shifts = s['contrast'].sum(1)
    vs = s['variance_shift'].sum(1)
    gm = np.concatenate((g[None],g+shifts[:,0],g+shifts[:,1],g+s['contrast'][:,0,1]))
    e2 = np.concatenate((v0[None],v0+vs[:,0],v0+vs[:,1],v0+s['variance_shift'][:,0,1]))
    pred = frozen(m,v,gm,e2)
    return (pred[:,1:]-pred[:,:1]).reshape(len(HORIZON),3,3,3)


def collect(n=8192,size=COUNT,repeat=False):
    w = native_array()[:,GRID.index(CUT)]
    ids = sites(w)
    z = data(HERE/'moments.npz')
    rows = []
    for i in range(size):
        c,j,k,_ = ids[i]
        index = 16+16*c+np.array([c,j,k])
        row = moments(unpack(w[i]),ids[i],i,n,i<4,repeat)
        row['forecast'] = predict(row,z['m'][i,index],z['v'][i,index])
        rows.append(row)
        if (i+1)%16==0:
            print('through',i,'CPU',round(process_time(),2))
    print('max native and softened gradient vs torch',max(r['audit'] for r in rows))
    return stack(rows)


def dist(y,z):
    m = np.abs(y-z)
    return fmt(z.mean(),np.median(m),np.sqrt(np.mean(m*m)),(np.sign(y)==np.sign(z)).mean(),
               spearmanr(y,z).statistic if np.ptp(z) else 0.)


def compare(z):
    a = data(HERE/'active.npz')
    w = native_array()
    ids = a['ids']
    i = np.arange(len(z['ce']))
    c,j,k,r = ids[:len(i)].T
    col = 16+c[:,None]*16+np.stack([c,j,k],1)
    ix = np.array([list(GRID).index(t) for t in ACTIVE])
    N = w[i[:,None,None],ix[None,:,None],col[:,None,:]]
    alt = np.stack([a['w'][i[:,None,None],list(a['arms']).index(name),np.arange(len(ACTIVE))[None,:,None],col[:,None,:]]
                    for name in TIMING],2)
    actual = N[:,:,None,:].astype(float)-alt.astype(float)
    print('Timing-credit audit. Positive implies stronger inhibition after label smoothing. 8192 cut')
    print('mean CE contribution (Rcc, Rcj, Rck), gradient over all uses then last')
    print(z['mean'].mean(0))
    print('per condition, contribution to gradient, all uses, final use')
    for ix,name in enumerate(TIMING):
        for h,key in enumerate(('falling','rising')):
            print(name,key,'CE',z['ce'][:,ix,h].mean(0),'soft minus native',z['contrast'][:,ix,h].mean(0))
    print('change to self-weight inhibition predicted sign from terminal adjoints vs measured')
    for use in range(2):
        dv = z['contrast'].sum(2)[:,:,use,0]
        show(('all','direct')[use]+' adj minus far gradient',mean(dv[:,0]-dv[:,1]))
    print('age site adj−far in raw inhibition, positive fraction, fixed 8192 gradient rank correlation and sign')
    pred = z['forecast']
    fixed = pred[:,1,:,0]-pred[:,1,:,1]
    for t,n in enumerate(ACTIVE):
        for site,key in enumerate(('c','j','k')):
            y = actual[:,t,0,site]-actual[:,t,1,site]
            forecast = fixed[:,0,site]
            print(n,key,fmt(y.mean(),(y>0).mean(),spearmanr(y,forecast).statistic,
                            (np.sign(y)==np.sign(forecast)).mean()))
    print('teacher contrast applied-minus-native beta, mean truth, |truth| median, RMS truth and majority sign.')
    print('forecast block: mean, median absolute error, RMSE, strict sign incl exact zeros, Spearman')
    for ix,t in enumerate(HORIZON):
        u = list(ACTIVE).index(CUT+t)
        for tr in (0,1,2,3):
            for branch in range(3 if tr==3 else 1):
                delta = lambda val: val[:,tr] if tr!=3 else val[:,0]-val[:,1]
                y = delta(actual[:,u,:,branch])
                q = [dist(y,delta(pred[:,ix,b,:,branch])) for b in range(3)]
                print(t,(*TIMING,'A-F')[tr],('c','j','k')[branch],fmt(y.mean(),np.median(abs(y)),np.sqrt((y*y).mean()),
                     max((y>0).mean(),(y<0).mean())),'all',q[0],'final',q[1],'fall only',q[2])


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='check':
        v = collect(512,3)
        print('ok',v['forecast'].shape)
    elif mode=='report':
        for p in sorted(HERE.glob('credit*.npz')):
            print(p.name)
            compare(data(p))
    else:
        n = COUNT if mode=='main' else GROUP
        v = collect(8192,n,mode=='repeat')
        fn = HERE/f'credit_{mode}.npz'
        if fn.exists():
            old = data(fn)
            for k,x in v.items():
                np.testing.assert_array_equal(x,old[k])
        else:
            np.savez(fn,**v)
        print('sealed opening forecast',digest(*v.values()))
