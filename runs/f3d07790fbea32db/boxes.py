"""What accuracy do exact counterexamples predict on other inputs?"""
import sys
from time import process_time
import numpy as np

from data import CACHE, END, choices, normal, weights
from fit import ARCHIVE, predict
from learn import scores
from stats import header, ratio
from trades import strict


def boxes():
    from experiments.choice_order import BOXES, corners
    return {k:corners(v) for k,v in BOXES.items() if k!='small1'}


def rays(x, box):
    p = box/np.linalg.norm(box,axis=1,keepdims=True)
    q = x/np.linalg.norm(x,axis=1,keepdims=True)
    return (q@p.T).max(1)


def clustered(name, box, seed, dev):
    w = weights(name)
    yy = strict(w,box)
    parity = np.array([i.bit_count()%2 for i in range(8)])
    assert yy[0]!=yy[1] and np.array_equal(yy, yy[parity])
    print('integer witness',name,yy.tolist(),'Gaussian jitter PCG64',seed)
    methods = ('P','T','S','Wide') if not dev else ('P',)
    for method in methods:
        if dev:
            p = scores(box.astype(float),method,40,np.zeros(3260)).argmax(1)
        else:
            p = predict('main',name,END,method,box.astype(float)).argmax(1)
        print('witness',name,method,p.tolist(),'matches',(p==yy).sum())
        if method in ('P','Wide'):
            assert (p==yy).sum()<8
    rng = np.random.default_rng(seed)
    count = 128 if dev else 2048
    box = box/np.sqrt(np.mean(box**2))
    bits = (box!=box[0]).astype(int)
    jitter = rng.normal(size=(count,10,2))[:,np.arange(10),bits]
    for scale in (.0005,.01,.1):
        x = box[None]+scale*jitter
        y = choices(w,x.reshape(-1,10)).reshape(count,8)
        same = (y==yy).all(1)
        print('jitter',name,scale,'groups',count,'same parity',same.sum(),'of',count,
              'same corners',np.mean(y==yy))
        if not dev:
            for method in methods:
                p = predict('main',name,END,method,x.reshape(-1,10)).argmax(1).reshape(count,8)
                wrong = (p!=y).sum(1)
                if method in ('P','Wide'):
                    assert not np.any(same & (wrong==0))
                print('jitter misses',name,scale,method,'rate',wrong.mean()/8,'matcheight',(wrong==0).sum(),
                      'matcheight among unchanged',np.count_nonzero(same & (wrong==0)))


def proximity(bxs):
    x = np.vstack([normal(s,65536) for s in (1767000,1767001)])
    aux = normal(1771100,131072)
    with np.load(CACHE/f'test-{END}.npz') as data:
        y,p = data['y'],data['P']
    print('ray threshold n=131072 PCG64=1771100 q=.99. Matched shams permute values in each selected row.')
    gap = np.sort(x,1)[:,-3:]
    min_gap = np.diff(gap,axis=1).min(1)/np.linalg.norm(x,axis=1)
    near = min_gap<=np.quantile(min_gap,.01)
    sets,diff = [],[]
    for j,name in enumerate(ARCHIVE):
        cutoff = np.quantile(rays(aux,bxs[name]),.99)
        use = rays(x,bxs[name])>=cutoff
        shuffle = np.random.default_rng(1771110+j).permuted(x[use],axis=1)
        np.testing.assert_array_equal(np.sort(x[use],1),np.sort(shuffle,1))
        d = (predict('main',name,END,'P',shuffle).argmax(1)!=choices(weights(name),shuffle))
        fake = np.zeros(len(x),bool)
        fake[use] = d
        error = y[j]!=p[j]
        print('ray',name,'cutoff',cutoff,'selected',use.sum(),'miss all/near/matched/nearest-gap',
              error.mean(),error[use].mean(),d.mean(),error[near].mean())
        sets.append(use)
        diff.append(fake)
    error = p!=y
    use = np.stack(sets)
    print('CI ray-matched P disagreement',(ratio(error & use,use)-ratio(np.stack(diff),use)).show())


if __name__=='__main__':
    start = process_time()
    header()
    dev = sys.argv[1]=='dev'
    bxs = boxes()
    for j,name in enumerate(('s0','s1') if dev else ARCHIVE):
        clustered(name,bxs[name],1779968+j if dev else 1771120+j,dev)
    if not dev:
        proximity(bxs)
    print('boxesCPU',round(process_time()-start,3))
