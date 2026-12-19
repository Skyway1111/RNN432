"""A second hard-label fit and an independent rank-based certificate sampler."""
from time import process_time
from itertools import combinations
import sys
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import beta
from data import END, choices, normal, weights
from fit import ARCHIVE, fit, read
from learn import scores
from stats import header, ratio, row


def draws(n, seed):
    """Sample rank quantiles directly, without selecting positions from a Gaussian draw."""
    rng = np.random.default_rng(seed)
    branch = rng.integers(0,2,size=n)
    top = rng.beta(10-branch,branch+1)
    second = top*rng.random(n)**(1/(9-branch))
    ph = 8*(1-top)/(8*(1-top)+second)
    pos = rng.permuted(np.broadcast_to(np.arange(10),(n,10)),axis=1)
    pos[:,2:9].sort(axis=1)
    hi = top+(1-top)*rng.random(n)
    lo = second*rng.random(n)
    lower = rng.random((n,7))
    upper = ndtri(top)
    v = ndtri(second)
    sample = np.column_stack([upper,v,ndtri(second[:,None]*lower),
                              ndtri(np.where(rng.random(n)<ph,hi,lo))])
    stats = np.column_stack([sample.mean(1), (sample*sample).mean(1),
                             ndtr(sample.max(1))**10, ph])
    z = (stats.mean(0)-[0,1,.5,.5])/(stats.std(0,ddof=1)/np.sqrt(n))
    print('independent law checks row mean, second moment, CDF(max)^10, high weight',
          stats.mean(0), 'z',z)
    assert np.max(abs(z))<6
    sel = np.flatnonzero((upper-v<.125)|(v<.15))
    patterns = (np.arange(128)[:,None]//(2**np.arange(7)))%2
    for start in range(0,len(sel),64):
        r = sel[start:start+64]
        ul = np.where(patterns[None],1-lower[r,None],lower[r,None])
        xx = np.empty((len(r),256,10))
        xx[:,:,0] = upper[r,None]
        xx[:,:,1] = v[r,None]
        xx[:,:128,2:9] = ndtri(ul*second[r,None,None])
        xx[:,128:,2:9] = xx[:,:128,2:9]
        xx[:,:128,9] = ndtri(lo[r,None])
        xx[:,128:,9] = ndtri(hi[r,None])
        yield r,ph[r],np.take_along_axis(xx,np.argsort(pos[r],axis=1)[:,None,:],axis=2)


def census(dev):
    import torch
    from audit import net
    from trades import find, strict, kl_lower
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    n = 2048 if dev else 65536
    seed = 1779988 if dev else 1771200
    names = ('s0',) if dev else ARCHIVE
    print('alternative rank draws', seed,n,names)
    with torch.no_grad():
        models = [net(name,END) for name in names]
        mass = np.zeros((len(names),n))
        sets = np.zeros(len(names),int)
        for group,wh,cube in draws(n,seed):
            for j, m in enumerate(models):
                x = torch.from_numpy(cube.reshape(-1,10,1))
                y = m[1](m[0](x)[1][0]).argmax(1).numpy().reshape(-1,256)
                r,ix = find(y)
                if not len(r):
                    continue
                pts = cube[r[:,None],ix]
                # Both quartets have identical multisets on each coordinate pair.
                for a,b in combinations(range(10),2):
                    uv = pts[:,:,[a,b]]
                    bits = uv>uv.min(1,keepdims=True)
                    code = bits[...,0]+2*bits[...,1]
                    np.testing.assert_array_equal(np.sort(code[:,:4],1),np.sort(code[:,4:],1))
                np.testing.assert_array_equal(strict(weights(names[j]),pts.reshape(-1,10)),y[r[:,None],ix].ravel())
                c = np.where(ix>=128,wh[r,None],1-wh[r,None]).min(1)/128
                np.add.at(mass[j],group[r],c)
                sets[j] += len(r)
    for name,v,num in zip(names,mass,sets):
        # A second simultaneous bound counts grids with cost at least 1/1024.
        k = (v>=1/1024).sum()
        cp = beta.ppf(.05/4,k,n-k+1)/1024 if k else 0.
        print('independent lower',name,'sets',num,'mean/se/KL/CP',
              *(f'{w:.10f}' for w in (v.mean(),v.std(ddof=1)/np.sqrt(n),kl_lower(v),cp)))


def second():
    x = np.vstack([normal(seed,65536) for seed in (1769200,1769201)])
    print('new test PCG64 1769200/1 n',len(x))
    guesses = {}
    for key in ('P','T'):
        pred = []
        for name in ARCHIVE:
            a,v = read('main',name,END,key)
            b,w = read('repeat',name,END,key)
            assert a==b
            z = scores(x,key,a,v)
            u = scores(x,key,b,w)
            pred.append(np.stack([z.argmax(1),u.argmax(1),((z+u)*.5).argmax(1)]))
        for j,method in enumerate(('first','second','mean')):
            guesses[key+'-'+method] = np.stack(pred)[:,j]
        print('calibration-specific disagreement',key,ratio(guesses[key+'-first']!=guesses[key+'-second']).show())
    y = np.stack([choices(weights(name),x) for name in ARCHIVE])
    ans = x.argsort(1)[:,-2]
    r = {name:row('refit '+name,y,ans,p,keep=True) for name,p in guesses.items()}
    for a,b in (('P-mean','P-first'),('T-mean','T-first'),('T-second','P-second'),
                ('T-mean','P-mean'),('T-first','P-mean')):
        for m in ('A','R','Q'):
            print('refit CI',a,'minus',b,m,(r[a][m]-r[b][m]).show())


if __name__=='__main__':
    start = process_time()
    header()
    cmd = sys.argv[1]
    if cmd in ('P','T'):
        fit('repeat',ARCHIVE,END,(cmd,),normal(1762002,524288),1762002)
    elif cmd=='second':
        second()
    else:
        census(cmd=='dev')
    print('replicate CPU',round(process_time()-start,3))
