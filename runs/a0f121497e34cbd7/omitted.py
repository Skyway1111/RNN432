"""Counterfactual prefixes agreeing exactly on ordered leaders, suffix and correct answer."""
from report import *
from scipy.special import ndtri

KEEP = (2,3,5)
DRAWS = 8


def blocks(x,uniform,k):
    n = len(x)
    ranks = (-x[:,:9]).argsort(1).argsort(1)
    low = x[:,:9][ranks==k-1]
    fill = ndtri(uniform*ndtr(low)[:,None,None])
    assert np.all(fill<low[:,None,None])
    z = np.empty((n,DRAWS,10))
    z[:,:,:9] = np.where(ranks[:,None,:]<k,x[:,None,:9],fill)
    z[:,:,9] = x[:,9,None]
    flat = z.reshape(-1,10)
    j = (-flat[:,:9]).argsort(1)[:,:k].reshape(n,DRAWS,k)
    assert (j==j[:,:1]).all()
    y = (-flat).argsort(1)[:,1]
    assert (y.reshape(n,DRAWS)==(-x).argsort(1)[:,1,None]).all()
    idx = np.roll(np.arange(len(flat)).reshape(n,DRAWS),1,axis=1).ravel()
    return flat,y,idx


def oracle(y,pred):
    n = len(pred)//DRAWS
    r = pred.reshape(n,DRAWS)
    counts = np.eye(10,dtype=int)[r].sum(1)
    best = counts.max(1)
    counts[np.arange(n),y[::DRAWS]] = 0
    return np.array([best.sum(),len(y),counts.max(1).sum(),counts.sum(),(best<DRAWS).sum(),
                      (counts.max(1)<counts.sum(1)).sum(),n])


def trial(w,x,y,idx):
    a,r,o = w
    gamma,u = impulse.pulse(w)
    c = selected(gamma,a)[0]
    j = strongest(w,u)[c]
    h = forward(w,x[:,:9])
    z = h@r.T+x[:,9,None]*a
    v = z.clip(0)
    base = (v@o.T).argmax(1)
    diff = (h[idx]-h)*r[c]
    t = z[:,c]
    def change(delta):
        state = v.copy()
        state[:,c] = (t+delta).clip(0)
        return (state@o.T).argmax(1)
    pair = change(diff.sum(1))
    v[:,c] = v[idx,c]
    np.testing.assert_array_equal(pair,(v@o.T).argmax(1))
    power = (diff*diff).mean(0)
    act = (t>0).reshape(-1,DRAWS).sum(1)
    threshold = h@(-r[c]/a[c])
    predicted = impulse.two_inputs(w,impulse.leaders(x[:32]),c)[-1]
    assert (predicted.reshape(-1,DRAWS)==predicted[::DRAWS,None]).all()
    return dict(c=c,j=j,sign=a[c]>0,best=power.argmax(),share=power[j]/max(power.max(),1e-80),
                same=oracle(y,base),gate=np.array([np.maximum(act,DRAWS-act).sum(),len(y),
                np.sum((t>0)!=(t[idx]>0)),np.sum(abs(ndtr(threshold)-ndtr(threshold[idx])))]),
                actual=choices(base,base[idx],base,y),row=choices(base,pair,base,y),
                edge=choices(base,change(diff[:,j]),base,y),rest=choices(base,change(diff.sum(1)-diff[:,j]),base,y))


def collect(dev=False,repeat=False):
    if dev:
        g = data(CACHE/'dev.npz')['w'][:3,0]
        assert all(t in ACTIVE for t in FOCUS[:-1])
        w = g[:,[ACTIVE.index(t) for t in FOCUS[:-1]]+[-1]]
    else:
        w = native_array()[:GROUP if repeat else COUNT,[GRID.index(t) for t in FOCUS]]
    rows = []
    for i,seq in enumerate(w):
        rng = np.random.default_rng([DEV+1832 if dev else 2176980+int(repeat),i])
        n = 64 if dev else 1024
        x = rng.normal(size=(n,10))
        u = rng.random((n,DRAWS,9))
        cases = [blocks(x,u,k) for k in KEEP]
        q = stack([stack([trial(unpack(age),*args) for args in cases]) for age in seq])
        rows.append(q)
        assert (q['c']==q['c'][:,:1]).all()
        if (i+1)%32==0:
            print('through',i,'CPU',round(process_time(),2))
    if not dev:
        save('omitted'+('_repeat' if repeat else ''),rows,keep=np.array(KEEP),ages=np.array(FOCUS))
    return stack(rows)


def summarize(z):
    print('Conditional ranked resampling. n',len(z['same']),'draws per block',DRAWS)
    for i,age in enumerate(FOCUS):
        print('age',age,'kept | oracle overall / same wrong / gate, gate disagreement, mean gate CDF gap, top edge hit and ratio')
        print('method changed fraction, all changed, wrong destination, new wrong, wrong to wrong')
        for j,k in enumerate(KEEP):
            s = z['same'][:,i,j]
            b = z['gate'][:,i,j]
            d = s.sum(0)
            g = b.sum(0)
            print(k,fmt(d[0]/d[1],d[2]/d[3],g[0]/g[1],g[2]/g[1],g[3]/g[1],
                        (z['best'][:,i,j]==z['j'][:,i,j]).mean(),z['share'][:,i,j].mean()))
            for key in ['actual','row','edge','rest']:
                v = z[key][:,i,j].sum(0)
                print(key,fmt(v[0]/v[10]),*v[[0,3,5,7]])
                assert v[3]==v[5]+v[7]
                if key=='actual':
                    assert v[5]==v[0]-v[3]
            if k==2:
                show('empirical upper bound agreement',ratio(s[:,0],s[:,1]))
                show('empirical upper bound on same mistakes',ratio(s[:,2],s[:,3]))
                show('empirical upper bound on gate activity',ratio(b[:,0],b[:,1]))
                show('gate agreement on paired redraw',1-ratio(b[:,2],b[:,1]))
                print('raw all, errors, mixed blocks, differing wrong labels',d[1],d[3],*d[4:])
        for name in ['actual','row','edge','rest']:
            a = z[name][:,i]
            show(name+' change at two',ratio(a[:,0,0],a[:,0,10]))
            show(name+' change two minus five',ratio(a[:,0,0]-a[:,-1,0],a[:,0,10]))
        show('full minus row at two',ratio(z['actual'][:,i,0,0]-z['row'][:,i,0,0],s[:,1]))


if __name__=='__main__':
    if sys.argv[1]=='report':
        for file in sorted(HERE.glob('omitted*.npz')):
            summarize(data(file))
    else:
        summarize(collect('dev' in sys.argv,'repeat' in sys.argv))
