"""Recompute the training contrasts by arm name using CPU Torch and raw flat W."""
import sys
from pathlib import Path
import numpy as np
import torch as th

th.set_num_threads(1)
th.set_num_interop_threads(1)
HERE = Path(__file__).resolve().parent
ARMS = ('N','J','K','zJ','zK','D','zD','adj','far')


def load(name):
    with np.load(HERE/(name+'.npz')) as z:
        return dict(z)


def weights(raw):
    w = th.tensor(raw,dtype=th.double)
    return w[:16],w[16:272].view(16,16),w[272:].view(10,16)


def address(raw):
    a,r,_ = weights(raw)
    u = [a.relu()]
    for _ in range(8):
        u.append((r@u[-1]).relu())
    pulse = th.stack(u)
    tau = -(pulse@r.T)/a
    error = (tau-1).square().sum(0)
    c = int(error.masked_fill(a<=0,float('inf')).argmin())
    power = (pulse[1:]*r[c]).square().sum(0)
    power[c] = -1
    j,k = power.argsort(descending=True,stable=True)[:2]
    return c,int(j),int(k)


def panels(i,key=None):
    x = th.tensor(np.random.default_rng(2170000+i if key is None else [key,i]).normal(size=(4096,10)))
    (hi,lo),(idx,_) = (q.T for q in x[:,:9].topk(2))
    donor = x.clone()
    donor[th.arange(len(x)),idx] = -th.special.ndtri(th.special.ndtr(-lo)-th.special.ndtr(-hi))
    max_before = th.cat((th.zeros_like(x[:,:1]),x[:,:9].cummax(1).values.relu()),1)
    inc = (x-max_before).relu()
    (hi,lo),(idx,j) = (q.T for q in x.topk(2))
    keep = th.ones_like(x,dtype=th.bool)
    keep[th.arange(len(x)),idx] = keep[th.arange(len(x)),j] = False
    remainder = x[keep].view(len(x),8)
    order = []
    for b in (8,4):
        for t in (True,False):
            v = th.empty_like(x)
            v[:,b],v[:,9] = (hi,lo) if t else (lo,hi)
            v[:,[u for u in range(9) if u!=b]] = remainder
            order.append((v,9 if t else b))
    return x,donor,inc,order


def assess(raw,io,c,need_timing):
    a,r,o = weights(raw)
    x,donor,inc,order = io
    h = th.zeros((len(x),16),dtype=x.dtype)
    v = h.clone()
    err = th.zeros_like(a)
    for t in range(10):
        if t<9:
            v = (donor[:,t,None]*a + v@r.T).relu()
        else:
            j = int(((h-v)*r[c]).square().sum(0).argmax())
        h = (x[:,t,None]*a + h@r.T).relu()
        err += (h/a-inc[:,t,None]).square().sum(0)
    e = int(err.masked_fill(a<=0,float('inf')).argmin())
    ans = (h@o.T).argmax(1)
    acc = []
    if need_timing:
        for u,t in order:
            z = th.zeros_like(h)
            for d in u.T:
                z = (z@r.T+d[:,None]*a).relu()
            acc.append(float(((z@o.T).argmax(1)==t).double().mean()))
    return j,e,ans,np.array(acc),float((-r[c,c]).clip(-.5,1.5))


def run(t,n):
    act = load('active')
    native = load('ordinary')
    x = np.concatenate([native['earlier'],native['W'][:,None]],1)
    ix = list(native['steps']).index
    array = {'N':x[:,ix(t)]}
    for file in ([act] if t==65536 else [load('late'+str(g)) for g in range(4)]):
        slot = list(file['steps']).index(t)
        for l,name in enumerate(file['arms']):
            assert name not in array
            array[str(name)] = file['w'][:,l,slot]
    ref = load('paired'+str(t))
    contrast = []
    for i in range(n):
        c,j,k = address(x[i,ix(8192)])
        np.testing.assert_array_equal([c,j,k],act['ids'][i,:3])
        sample = panels(i)
        out = {}
        for tag in ARMS:
            timed = tag in ('D','zD','adj','far')
            who,e,ans,rates,beta = assess(array[tag][i],sample,c,timed)
            col = list(ref['arms']).index(tag)
            assert who==ref['edge'][i,col,c] and e==ref['Ep'][i,col]
            if timed:
                np.testing.assert_array_equal(rates,ref['timing'][i,col,:2,:,0].ravel())
            out[tag] = dict(vote=int(who==j)-int(who==k),who=who,ep=e,ans=ans,beta=beta,rates=rates)
        vals = []
        for tag in ('','z'):
            h,q = out[tag+'J'],out[tag+'K']
            vals.extend([(q['vote']-h['vote'])/2,h['who']!=q['who'],h['ep']!=q['ep'],
                         float((h['ans']!=q['ans']).double().mean())])
        vals.extend([out['zD']['beta']-out['D']['beta'],out['zD']['rates'][0]-out['D']['rates'][0]])
        v = out['far']['rates']-out['adj']['rates']
        vals.append(v[:2].mean()-v[2:].mean())
        contrast.append(vals)
    d = np.array(contrast)
    print('Independent Torch named audit',t,n,'addresses, senders, E+ and timing responses all exact')
    print('J,K | zJ,zK each lift, mismatches sender,receiver,answers | zD−D beta and H | teacher distance interaction')
    print(d.mean(0),'raw mismatch counts',d[:,[1,2,5,6]].sum(0))
    rng = np.random.default_rng(2176000)
    draw = rng.integers(n,size=(20000,n))
    for tag,v in [('lift',d[:,0]),('sign sham',d[:,4]),('lift vs sham',d[:,0]-d[:,4]),('switch vs sham',d[:,1]-d[:,5])]:
        print(tag,v.mean(),np.quantile(v[draw].mean(1),[.025,.975]))


def windows():
    z = load('window')
    names = ('N','J','K','earlyJ','earlyK','lateJ','lateK')
    np.testing.assert_array_equal(z['arms'],names)
    t = int(z['steps'][0])
    assert t==34545 and z['steps'][1]==t+1
    rate = np.float32(.01*.01**(2*t/2**20))
    shrink = np.float32(1)-np.float32(.001)*rate
    ids = load('active')['ids']
    for (c,j,k,_),w in zip(ids,z['w'],strict=True):
        for a,s in enumerate((j,k)):
            # At the switch, only the held parameter can differ in each matched pair.
            for held,free in ((1+a,3+a),(5+a,0)):
                np.testing.assert_array_equal(w[held,0],w[free,0])
                expected = w[free,1].copy()
                col = 16+c*16+s
                expected[col] = w[held,0,col]*shrink
                np.testing.assert_array_equal(w[held,1],expected)
    print('Independent first update after crossover exact',len(ids),t+1)
    for key,file in [(2176974,'timing_window'),(2176975,'timing_window_repeat')]:
        ref = load(file)
        n = len(ref['edge'])
        np.testing.assert_array_equal(ids[:n],ref['ids'])
        for i,(c,*_) in enumerate(ids[:n]):
            io = panels(i,key)
            y = io[0].argsort(1)[:,-2]
            for u in range(len(names)):
                j,e,ans,_,_ = assess(z['w'][i,u,-1],io,c,False)
                if u==0:
                    native = ans
                assert j==ref['edge'][i,u] and e==ref['ep'][i,u]
                same,wrong = ans==native,native!=y
                np.testing.assert_array_equal([int(v.sum()) for v in (same,same&wrong,wrong)],ref['answer'][i,u])
                assert float((ans==y).double().mean())==ref['accuracy'][i,u]
        print('Independent Torch window senders, receivers, agreement and exact mistakes',file,n)


if __name__=='__main__':
    if sys.argv[1]=='window':
        windows()
    else:
        run(*map(int,sys.argv[1:]))
