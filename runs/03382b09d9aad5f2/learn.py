"""Exploratory comparison. All test-time interventions are constant learned final biases."""
import sys
from time import process_time
import numpy as np
from data import HERE, ROOT, Network, draw, models, rng
from run import save

ARMS = ('native','signed','reverse','one gate','coordinate','coordinate reversed')
METRICS = ('joint','gain','loss','ordinary','ordinary gain','ordinary loss','fraction of box rms')


def intervals(net,v,y,bias,r,j):
    """With others fixed, each inequality is a + b*ReLU(z+t) > 0."""
    z = v[:,:,j,None]
    h = np.maximum(0.,v+bias)
    h[:,:,j] = 0.
    scores = h@net.O.T
    prior = np.take_along_axis(scores,y[:,:,None],axis=2)-scores
    np.put_along_axis(prior,y[:,:,None],1.,axis=2)
    slope = net.O[y,j,None]-net.O[:,j]
    root = -np.divide(prior,slope,out=np.zeros_like(prior),where=slope!=0)-z
    invalid = ((prior<=0)&(slope<=0)).any(axis=(1,2))
    left = np.max(root,axis=(1,2),initial=-r,where=(slope>0)&(prior<=0))
    right = np.min(root,axis=(1,2),initial=r,where=slope<0)
    right[invalid] = -np.inf
    return left,right


def best(l,h,old):
    m = l<h
    cur = int(((l<old)&(old<h)).sum())
    if m.sum() == cur:
        return old,cur
    vals,idx = np.unique(np.r_[l[m],h[m]],return_inverse=True)
    n = m.sum()
    count = np.cumsum(np.bincount(idx[:n],minlength=len(vals))-np.bincount(idx[n:],minlength=len(vals)))[:-1]
    mid = .5*(vals[1:]+vals[:-1])
    high = count.max()
    if high == cur:
        return old,cur
    assert high > cur
    chosen = np.argmin(np.where(count == high,abs(mid-old),np.inf))
    value = mid[chosen]
    assert ((l<value)&(value<h)).sum() == high
    return value,int(high)


def select(net,r,basic,fit,validation):
    v,_ = net.prepare(fit)
    y = fit[2]
    u,_ = net.prepare(validation)
    z = np.zeros_like(r)
    def held(d):
        return int((net.margins(u,validation[2],d)[0]>0).sum())
    base = int((net.margins(v,y)[0]>0).sum())
    all1 = []
    for j in range(len(r)):
        p = intervals(net,v,y,z,r[j],j)
        t,score = best(*p,0.)
        chosen = z.copy()
        chosen[j] = t
        all1.append((score,chosen))
    score,one = max(all1,key=lambda item:item[0])
    assert int((net.margins(v,y,one)[0]>0).sum()) == score
    selected = one if held(one)>held(z) else z
    candidates = [z,selected,basic]
    state = one.copy()
    for _ in range(3):
        before = score
        for j in range(len(r)):
            if r[j] == 0.:
                continue
            bounds = intervals(net,v,y,state,r[j],j)
            state[j],score = best(*bounds,state[j])
        assert int((net.margins(v,y,state)[0]>0).sum()) == score
        assert score >= before
        candidates.extend([state*.5,state.copy()])
        if before == score:
            break
    final = max(candidates,key=held)
    return np.stack([z,basic,-basic,selected,final,-final]),np.array([base,score])


def evaluate(net,bias,r,data,iid,main):
    u,_ = net.prepare(data)
    p,_ = net.prepare(main)
    h = net.drive(iid[:,:-1]) + iid[:,-1,None]*net.a
    gold = iid.argsort(1)[:,-2]
    stats,observed = [],[]
    for j,b in enumerate(bias):
        assert (abs(b) <= r).all()
        win = net.margins(u,data[2],b)[0]>0
        choice = net.live(h,b).argmax(1)==gold
        if j == 0:
            now,ordinary = win,choice
        fraction = np.divide(b,r,out=np.zeros_like(b),where=r>0)
        stats.append([win.mean(),(~now&win).mean(),(now&~win).mean(),
                      choice.mean(),(~ordinary&choice).mean(),(ordinary&~choice).mean(),
                      np.sqrt(np.mean(fraction**2))])
        observed.append(net.margins(p,main[2],b)[0]>0)
    return np.array(stats),np.array(observed)


def train(n=304):
    start = process_time()
    seeds,ws = models()
    with np.load(HERE/'main.npz') as f:
        box,basic,stats,sign = f['box'],f['bias'],f['stats'],f['counts'][:,:,:,0]
    out = []
    for i in range(n):
        net = Network(ws[i,0])
        train = draw(ROOT+2000+i,2048)
        val = draw(ROOT+3000+i,2048)
        bias,counts = select(net,box[i],basic[i],train,val)
        data = draw(ROOT+5000+i,8192)
        iid = rng(ROOT+5400+i).normal(size=(8192,10))
        m,actual = evaluate(net,bias,box[i],data,iid,draw(ROOT+i,64))
        assert np.array_equal(actual[1],stats[i,:,3,10])
        assert np.array_equal(actual[2],stats[i,:,3,11])
        assert not np.any(actual&(sign[i,:,3]<0))
        out.append((bias,counts,m,actual))
        if i%32 == 31 or i == n-1:
            print('through',i,'CPU',round(process_time()-start,2),flush=True)
    a,k,m,act = map(np.array,zip(*out))
    if n == len(ws):
        save(HERE/'learn.npz',bias=a,training=k,metrics=m,panel=act)
    return m


def report(m):
    print('PCG64 5445000+i fresh quartets 8192, 5445400+i ordinary 8192')
    print(ARMS)
    print(METRICS)
    print(m.mean(0).round(7))
    e = m[:,1:,[0,3]]-m[:,0:1,[0,3]]
    e = e.reshape(len(m),-1)
    g = rng(ROOT+5900)
    p = np.concatenate([g.multinomial(n,[1/n]*n,size=20000) for n in (176,128)],axis=1)/304
    b = p@e
    print('exploratory paired pointwise percentile 95%, joint and ordinary vs native by arm')
    print(np.c_[e.mean(0),np.quantile(b,[.025,.975],axis=0).T].round(7))
    diff = m[:,4,0]-m[:,1,0]
    print('coordinate minus signed (joint)',diff.mean(),np.quantile(p@diff,[.025,.975]))


if __name__ == '__main__':
    if 'report' in sys.argv:
        report(np.load(HERE/'learn.npz')['metrics'])
    elif 'quick' in sys.argv:
        train(3)
    else:
        report(train())
