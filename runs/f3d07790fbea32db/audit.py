"""Independent decisions. Torch's fused RNN, direct sums, sorted pinball and raw counts."""
from itertools import combinations
from time import process_time
import sys
import numpy as np
import torch
from scipy.stats import t
from data import CACHE, END, digest, weights
from fit import ARCHIVE, FRESH, read
from az.zoo import initialize


def direct(x, tag, c, w):
    # Sort to sum all positive excesses by cumulative sums.
    p = np.clip(x,0,None)
    n = p-x
    y = p-.1*n
    v = -np.sort(-y,1)
    rule = (2*np.arange(10)-1)*v-2*np.cumsum(v,axis=1)
    out = c*np.take_along_axis(rule, np.argsort(np.argsort(-y,1),1),axis=1)
    out += p@w[:100].reshape(10,10)+n@w[100:200].reshape(10,10)
    if tag=='U':
        return out
    edges = list(combinations(range(10),2))
    for j, (u,v) in enumerate(((p,p),(n,n),(p,n),(n,p))):
        a = np.column_stack([np.clip(u[:,i], 0, v[:,k]) for i,k in edges])
        out += a@w[200+450*j:650+450*j].reshape(45,10)
    # q_ij as length covered in [.9 x_i, 1.1 x_i] divided by interval width.
    gate = np.empty((len(x),10,10))
    for i in range(10):
        d = .2*p[:,i,None]
        gate[:,i] = (np.maximum(0,np.minimum(x,1.1*p[:,i,None])-.9*p[:,i,None])/
                     np.where(d>0,d,1))
        gate[:,i,i]=0
    for index, (i,j) in enumerate(edges+[(j,i) for i,j in edges]):
        row = p[:,i]*gate[:,i,j]
        if tag!='P':
            count = sum(gate[:,i,k] for k in range(10) if k!=j and k!=i)
            if tag=='S':
                count = np.clip(count,0,1)
            row *= 1-(.5 if tag=='T' else 1.)*count
        out += row[:,None]*w[2000+10*index:2010+10*index]
    for edge, (i,j) in enumerate(edges):
        d = x[:,i]-x[:,j]
        s = (x[:,i]+x[:,j]-abs(d))/2
        h = s-2*abs(d)
        r = np.flatnonzero(h>0)
        if tag=='P':
            q = d[r,None]-s[r,None]*np.array([-.25,-.12,-.065,-.025,0,.04,.085,.18])
        else:
            q = np.delete(x[r],(i,j),axis=1)-.92*s[r,None]
        z = np.minimum(h[r,None],np.maximum(0,10*q))@w[2900+8*edge:2908+8*edge]
        out[r,i] += z
        out[r,j] -= z
    return out


def net(name, step):
    layers = initialize(1779998).double()
    for param, value in zip(layers.parameters(), weights(name,step)):
        param.copy_(torch.tensor(value).reshape(param.shape))
    return layers


def labels(x, names, step, methods):
    ans = np.argpartition(x,-2,axis=1)[:,-2]
    all_rows = []
    for name in names:
        model = net(name, step)
        pars = {k: read('main',name,step,k) for k in methods}
        result = []
        for start in range(0,len(x),8192):
            v = x[start:start+8192]
            h = model[0](torch.from_numpy(v[:,:,None]))[1][0]
            y = model[1](h).argmax(1).numpy()
            result.append(np.stack([y, *(direct(v,k,*pars[k]).argmax(1) for k in methods)]))
        all_rows.append(np.hstack(result))
    out = np.stack(all_rows)
    return ans,dict(zip(('y',*methods),np.moveaxis(out,1,0)))


def independent_metrics(y, p, a):
    agree = y==p
    neterr = y!=a
    merr = p!=a
    tp = (neterr&agree).sum(0)
    ac = agree.mean(0)
    r = tp.sum()/neterr.sum()
    q = tp.sum()/merr.sum() if merr.sum() else np.nan
    return dict(A=(ac.mean(),ac), R=(r,(tp-r*neterr.sum(0))/neterr.sum(0).mean()),
                Q=(q,(tp-q*merr.sum(0))/merr.sum(0).mean()) if merr.sum() else (q,ac*0))


def audit_archive(dev=False):
    methods = ('P','T','S','W','U')
    if dev:
        # A test vector for the independently compiled sparse and dense formulas.
        from learn import scores
        rng = np.random.default_rng(1779991)
        x = rng.normal(size=(1373,10))
        for key in methods:
            w = rng.normal(size=200 if key=='U' else 3260)
            a,b = scores(x,key,40,w),direct(x,key,40,w)
            np.testing.assert_allclose(a,b,atol=1.e-10)
            print('direct raw scores dev',key,'max error',abs(a-b).max())
        from data import choices
        m = net('s1', END)
        y = m[1](m[0](torch.tensor(x[:,:,None]))[1][0]).argmax(1).numpy()
        np.testing.assert_array_equal(y, choices(weights('s1'),x))
        print('fused recurrence vs iid label function passed')
        return
    for seeds in ((1767000,1767001),(1769000,1769001)):
        x = np.vstack([np.random.Generator(np.random.PCG64(seed)).normal(size=(65536,10)) for seed in seeds])
        a,d = labels(x,ARCHIVE,END,methods)
        if seeds[0]==1767000:
            with np.load(CACHE/f'test-{END}.npz') as old:
                for key,arr in (('answer',a),*d.items()):
                    delta = np.count_nonzero(arr!=old[key])
                    print('audit same panel',key,'mismatches',delta,'of',arr.size)
                    assert delta==0
        y = d.pop('y')
        d['sort'] = np.broadcast_to(a,y.shape)
        out = {}
        print('audit archive PCG64',seeds, 'n',len(x),'weights',ARCHIVE,'inputs',digest(x))
        for k,p in d.items():
            res = out[k] = independent_metrics(y,p,a)
            print('audit rates',k,'A R Q',*(f'{res[key][0]:.7f}' for key in res),
                  'sameWrong',np.count_nonzero((p==y)&(y!=a)))
        for aa,bb,key in (('P','sort','A'),('P','U','A'),('T','P','A'),('T','P','R'),
                          ('S','P','A'),('S','P','R'),('S','W','A')):
            mu,u = out[aa][key]
            v,z = out[bb][key]
            h = 1.96*np.std(u-z,ddof=1)/np.sqrt(len(x))
            print('audit CI',aa+'-'+bb,key,*(f'{q:.7f}' for q in (mu-v,mu-v-h,mu-v+h)))


def audit_fresh():
    x = np.random.default_rng(1769010).normal(size=(32768,10))
    a,d = labels(x,FRESH,16384,('P','T','S'))
    y = d.pop('y')
    print('audit fresh step=16384 seed=1769010 n',len(x),'starts',len(FRESH),'inputs',digest(x))
    for key,p in d.items():
        hit = y==p
        z = (hit&(p!=a)).sum(1)
        for metric,vals in (('A',hit.mean(1)),('R',z/(y!=a).sum(1)),('Q',z/(p!=a).sum(1))):
            se = vals.std(ddof=1)/np.sqrt(len(vals))
            h = t.ppf(.975,len(vals)-1)*se
            print('audit fresh tCI',key,metric,*(f'{v:.7f}' for v in (vals.mean(),vals.mean()-h,vals.mean()+h)))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = process_time()
    with torch.no_grad():
        if sys.argv[1]=='fresh':
            audit_fresh()
        else:
            audit_archive(sys.argv[1]=='dev')
    print('audit CPU', round(process_time()-start,3))
