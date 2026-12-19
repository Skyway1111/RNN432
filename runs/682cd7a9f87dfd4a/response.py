"""Post-primary local response. N and U differ by one applied force, all weights can move."""
import sys
from time import monotonic

from scipy.special import softmax
from scipy.stats import spearmanr

from analytic import FIELDS,panels,multiplier
from spec import *

HOLD = FIRST+768
STEPS = 64
TAGS = 'direct curved CE read_only row recurrent full'.split()


def curvature(w,x):
    a,r,o = unpack(w)
    h = cond(w,x,True)
    prob = softmax(h[:,9]@o.T,axis=1)
    # Each row of g is a final logit's derivative with respect to all 432 tied weights.
    g = np.zeros((len(x),10,432))
    out = g[:,:,272:].reshape(-1,10,10,16)
    out[:,np.arange(10),np.arange(10)] = h[:,9,None]
    p = o[None]*(h[:,9,None]>0)
    for t in range(9,-1,-1):
        g[:,:,:16]+=p*x[:,t,None,None]
        if t:
            g[:,:,16:272].reshape(-1,10,16,16)[:]+=p[:,:,:,None]*h[:,t-1,None,None]
            p = (p@r)*(h[:,t-1,None]>0)
    g-=(prob[:,None]@g)
    g*=np.sqrt(prob[:,:,None]/len(x))
    g = g.reshape(-1,432)
    return g.T@g


def dynamics(h,v,d,idx,cols):
    # Reference gradient minus edited, and edited parameters minus reference.
    where = np.flatnonzero(cols==idx)[0]
    H = h[np.ix_(cols,cols)]
    m = np.zeros(len(cols))
    diff = m.copy()
    for t in range(CUT,CUT+STEPS):
        m = .9*m-.1*(H@diff)
        m[where]+=.1*d
        step = LR[t]/(1-.9**(t+1))/(np.sqrt(v[cols]/(1-.999**(t+1)))+1e-8)
        diff = (1-.001*LR[t])*diff+step*m
    return diff[where]


def forecast(state,j,x,forecast):
    row = dict(zip(FIELDS,forecast))
    w,m,v = state.astype(float)
    h = curvature(w,x)
    idx = 16+17*j
    np.testing.assert_allclose(h[idx,idx],row['hess'],rtol=1e-10,atol=1e-13)
    d = row['dA']
    y = dynamics(h,v,d,idx,np.array([idx]))
    np.testing.assert_allclose(y,row['dA64_curve'],rtol=1e-6,atol=1e-10)
    candidates = support(j)[1:]
    qs = [dynamics(h,v,d,idx,k) for k in candidates]
    return np.array([row['dA64'],y,row['ce64'],*qs])


def results(y,p):
    print('target n mean rms',len(y),y.mean(),np.sqrt(np.mean(y**2)))
    for name,q in zip(TAGS,p.T):
        scale = (q@y)/(q@q)
        print(name,'mean, rmse, scale, scaled rmse, rho, range',q.mean(),np.sqrt(np.mean((q-y)**2)),scale,
              np.sqrt(np.mean((scale*q-y)**2)),spearmanr(q,y).statistic,q.min(),q.max())


def process(data,first,n):
    start = monotonic()
    x = panels(TEST)[2]
    rows = [forecast(s,j,x,p) for s,j,p in zip(data['state'][first:first+n,0],data['sites'][first:first+n,0],
                                                data['forecast'][first:first+n])]
    p = np.stack(rows)
    print('predictions',len(p),digest(p),'seconds',monotonic()-start)
    assert np.isfinite(p).all()
    return p


def develop(a,n):
    z = dict(np.load(HERE/'cut.npz'))
    b = np.load(HERE/'active.npz')['history'][a:a+n,:,1].clip(-.5,1.5).astype(float)
    y = b[:,0]-b[:,ARMS.index('U')]
    p = process(z,a,n)
    results(y,p)
    np.savez(CACHE/f'local{a}-{n}.npz',pred=p,truth=y)


PATHS = ('curved','read_only','row','recurrent','full')


def support(j):
    idx = 16+17*j
    return (np.array([idx]),np.r_[idx,272:432],np.r_[j,16+16*j:32+16*j],np.arange(272),np.arange(432))


def masks(sites):
    matrix = np.zeros((len(sites),len(PATHS),2,432),bool)
    for i,j in enumerate(sites[:,0]):
        for k,index in enumerate(support(j)):
            matrix[i,k,:,index] = True
    return matrix.reshape(-1,432)


def restricted(dev):
    from acquire import load,record,BLOCK
    from train import Trainer,resources,setup,th

    class Restricted(Trainer):
        def __init__(self,kernel,n):
            self.allowed = th.ones((n*2*len(PATHS),432),device='cuda',dtype=th.bool)
            super().__init__(kernel,n,('N','U')*len(PATHS))

        def step(self):
            w = self.w.detach()
            previous = w.clone()
            super().step()
            w.copy_(th.where(self.allowed,w,previous))

    kernel = setup()
    n = 8 if dev else BLOCK
    tr = Restricted(kernel,n)
    if dev:
        unedited = Trainer(kernel,n,('N','U'))
    for i in range(768,769 if dev else 1024,BLOCK):
        if dev:
            data = load('dev',0)
            state,sites = data['cut'],data['sites']
            seed = DEV+1400
        else:
            state,sites = load('pre',i)['state'][:,0],load('forecast',i)['sites']
            seed = FIRST+i+4000
        mask = masks(sites)
        tr.allowed.copy_(th.as_tensor(mask,device='cuda'))
        tr.start(state,CUT,seed,sites)
        end = tr.run((CUT+1,CUT+STEPS))
        w = end['w'].reshape(n,len(PATHS),2,2,432)
        m = mask.reshape(n,len(PATHS),2,432)
        original = np.broadcast_to(state[:,None,None,0],m.shape)
        np.testing.assert_array_equal(w[:,:,:,1][~m],original[~m])
        first = np.where(m,w[:,-1:,:,0],original)
        np.testing.assert_array_equal(w[:,:,:,0],first)
        if dev:
            unedited.start(state,CUT,seed,sites)
            ref = unedited.run((CUT+1,CUT+STEPS))
            np.testing.assert_array_equal(w[:,-1],ref['w'])
            np.testing.assert_array_equal(w[:,-1],data['w'][:,[0,ARMS.index('U')],:2])
            print('restricted reference trajectories and frozen masks exact')
        else:
            record('restricted',i,dict(w=w[:,:,:,1],probes=end['x']))
    resources()


def cpucheck():
    import torch as th
    th.set_num_threads(1)
    rng = np.random.default_rng(DEV+950)
    w = rng.normal(size=432)/5
    x = rng.normal(size=(8,10))
    def f(p):
        h = th.zeros(len(x),16,dtype=p.dtype)
        for xt in th.tensor(x.T):
            h = th.relu(xt[:,None]*p[None,:16]+h@p[16:272].view(16,16).T)
        return h@p[272:].view(10,16).T
    z = th.tensor(w)
    jac = th.func.jacrev(f)(z)
    p = f(z).softmax(1)
    b = th.diag_embed(p)-p[:,:,None]*p[:,None]
    ref = (jac.transpose(1,2)@b@jac).mean(0).numpy()
    err = abs(ref-curvature(w,x)).max()
    print('independent torch.func.jacrev GGN max abs error',err)
    assert err<1e-12
    mask = masks(np.column_stack((np.arange(16),np.arange(16)))).reshape(16,-1,2,432)
    np.testing.assert_array_equal(mask[:,:,0],mask[:,:,1])
    np.testing.assert_array_equal(mask[:,:,0].sum(2),np.tile([1,161,17,272,432],(16,1)))


def newblocks(name):
    from blocks import read
    parts = [read(name,i) for i in range(768,1024,32)]
    return {k:np.concatenate([part[k] for part in parts]) for k in parts[0]}


def lock():
    z = dict(**newblocks('pre'),**newblocks('forecast'))
    fresh = process(z,0,256)
    with np.load(CACHE/'local0-512.npz') as f:
        pred,y = f['pred'],f['truth']
    q = pred[:,0]
    c = np.linalg.lstsq(np.column_stack((q,q*abs(q))),y,rcond=None)[0]
    scale = y@pred/(pred*pred).sum(0)
    data = dict(state=z['state'],sites=z['sites'],forecast=z['forecast'],local=fresh,scale=scale,
                quad=c,calibration=pred)
    print('frozen before 64-step test, scale and signed quadratic',scale,c)
    print('response forecast digest',digest(*data.values()))
    np.savez_compressed(HERE/'response_cut.npz',**data)


def pack():
    z = newblocks('restricted')
    pred = np.load(HERE/'response_cut.npz')
    beta = -np.take_along_axis(z['w'],(16+17*pred['sites'][:,0])[:,None,None,None],axis=-1)[...,0]
    assert np.isfinite(beta).all()
    print('response archive',z['w'].shape,digest(*z.values()))
    np.savez_compressed(HERE/'response.npz',**z)


def verify():
    from analytic import freeze
    cut = dict(np.load(HERE/'response_cut.npz'))
    obs = np.load(HERE/'response.npz')
    x = obs['w']
    mask = masks(cut['sites']).reshape(x.shape)
    np.testing.assert_array_equal(x[~mask],np.broadcast_to(cut['state'][:,0,None,None,0],x.shape)[~mask])
    fresh = freeze(cut['state'][:,0])
    for k in ('sites','forecast'):
        np.testing.assert_array_equal(fresh[k],cut[k])
    np.testing.assert_array_equal(cut['local'],process(cut,0,256))
    b = np.load(HERE/'active.npz')['history'][:,:,1].clip(-.5,1.5).astype(float)
    y = b[:,0]-b[:,ARMS.index('U')]
    p = cut['calibration']
    np.testing.assert_array_equal(y@p/(p*p).sum(0),cut['scale'])
    q = p[:,0]
    np.testing.assert_array_equal(np.linalg.lstsq(np.column_stack((q,q*abs(q))),y,rcond=None)[0],cut['quad'])
    print('exact local forecasts, frozen parameters and development-only calibration')


def summary():
    from report import Draws,line
    cut = dict(np.load(HERE/'response_cut.npz'))
    w = np.load(HERE/'response.npz')['w']
    idx = 16+17*cut['sites'][:,0]
    b = -np.take_along_axis(w,idx[:,None,None,None],axis=-1)[...,0].astype(float)
    y = b.clip(-.5,1.5)
    target = y[:,:,0]-y[:,:,1]
    full = target[:,-1]
    raw = b[:,-1,0]-b[:,-1,1]
    p = cut['local']
    paired = p[:,[TAGS.index(k) for k in PATHS]]
    boot = Draws(len(w))
    print('\nLocal response on fresh starts',HOLD,HOLD+len(w)-1,'ordered, fixed panel')
    print('frozen digest',digest(*cut.values()),'scale and quadratic',cut['scale'],cut['quad'])
    print('Rjj, Rjj+readout, input+receiving row, all input+recurrent, full. Raw target mean and times clipped',raw.mean(),(raw!=full).sum())
    print("actual mean and RMS",full.mean(),np.sqrt(np.mean(full**2)))
    def trial(label,x,threshold=None):
        line(label,x.mean(),boot.means(x),threshold)
    def rms(v):
        sq = np.mean(v.reshape(len(w),-1)**2,axis=1)
        return np.sqrt(np.r_[sq.mean(),boot.means(sq)])
    def stat(label,z,t=None):
        line(label,z[0],z[1:],t)
    errors = {}
    rank = {}
    for name,v in zip(TAGS,p.T):
        for prefix,r in [('',v),('scaled ',v*cut['scale'][TAGS.index(name)])]:
            k = prefix+name
            errors[k] = rms(r-full)
            stat('fresh RMSE '+k,errors[k])
        value,rep = boot.rank(full,v)
        rank[name] = np.r_[value,rep]
        stat('fresh rho '+name,rank[name],.96 if name=='full' else None)
    q = p[:,0]
    c,d = cut['quad']
    errors['quadratic'] = rms(c*q+d*q*abs(q)-full)
    stat('fresh RMSE quadratic',errors['quadratic'])
    stat('fresh RMSE zero',rms(full))
    stat('fresh .025 minus full RMSE',.025-errors['full'],0.)
    stat('fresh .8 CE minus full RMSE',.8*errors['CE']-errors['full'],0.)
    for key in ('direct','curved','row','recurrent','scaled direct','quadratic'):
        stat('fresh RMSE '+key+' minus full',errors[key]-errors['full'],0. if key in ('direct','curved') else None)
    for key in ('scaled direct','quadratic','scaled recurrent'):
        stat('fresh RMSE '+key+' minus scaled full',errors[key]-errors['scaled full'],0. if key=='scaled direct' else None)
    stat('fresh rho full minus direct',rank['full']-rank['direct'])
    for k,name in enumerate(PATHS):
        trial('fresh actual '+name,target[:,k])
        trial('fresh predicted '+name,paired[:,k])
        trial('fresh bias '+name,paired[:,k]-target[:,k])
        stat('fresh matched RMSE '+name,rms(paired[:,k]-target[:,k]))
        stat('fresh direct RMSE '+name,rms(q-target[:,k]))
        print('correct sign, zero truth',name,np.sum(target[:,k]*paired[:,k]>0),np.sum(target[:,k]==0))
    trial('actual full minus Rjj only',full-target[:,0],.015)
    trial('actual hidden minus Rjj+output',target[:,3]-target[:,1],.005)
    diff = full-target[:,3]
    stat('.005−absolute mean(full−hidden)',.005-abs(np.r_[diff.mean(),boot.means(diff)]),0.)
    actual = rms(paired-target)
    general = rms(paired[:,-1:]-target)
    stat('joint RMSE matching trainable coordinates',actual)
    stat('joint RMSE full for every mask',general)
    stat('joint RMSE reduction',general-actual,0.)
    print('largest absolute errors, seed, predicted, observed full, clipped, all observations')
    for i in np.argsort(-abs(paired[:,-1]-full))[:10]:
        print(HOLD+i,paired[i,-1],full[i],raw[i]!=full[i],target[i])


def main():
    mode = sys.argv[1]
    if mode=='dev':
        develop(*map(int,sys.argv[2:4]))
    elif mode in ('pilot','run'):
        restricted(mode=='pilot')
    else:
        {'check':cpucheck,'lock':lock,'pack':pack,'audit':verify,'report':summary}[mode]()


if __name__=='__main__':
    main()
