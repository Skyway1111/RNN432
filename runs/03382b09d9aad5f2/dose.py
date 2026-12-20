"""Bracket the minimum successful dose for each later gain, with two end certificates."""
from io import BytesIO
from time import process_time
import sys

import numpy as np
from data import HERE, ROOT, Network, draw, models, rng
from exact import Case,static_coeffs
from restrict import axes
from run import save
from solve import Query

GRID = [np.r_[1:65,72:129:8,144:257:16]/64, np.arange(1,97)/800]


def widen(c):
    # Scale the hidden and margin integer numerators to represent d=k/64 exactly.
    c.z = [[v<<6 for v in row] for row in c.z]
    c.delta = [v<<6 for v in c.delta]
    c.base = [v<<6 for v in c.base]
    c.E += 6
    c.den <<= 6
    c.d4 <<= 6
    c.t4 <<= 6


def budget(c,rmsbox,g,idx):
    d = float(GRID[g][idx])
    if g:
        v = rmsbox*(d/.05)
        return c.radius(v),v
    r = [z*int(d*64)//64 for z in c.delta]
    return r,np.array([a/(1<<c.E) for a in r])


def find(c,v,net,rmsbox,g,stream):
    # Index -1 is zero dose (failed natively), len(grid) is untested above the grid.
    size = len(GRID[g])
    a,b = -1,size
    while b>a+1:
        m = (a+b)//2
        r,_ = budget(c,rmsbox,g,m)
        if any(axes(c,r)):
            a = m
        else:
            b = m
    analytic = b
    a,b = -1,size
    left = right = None
    nodes = 0
    while b>a+1:
        m = (a+b)//2
        r,rad = budget(c,rmsbox,g,m)
        q = Query(c,net,v,rad,r,1023)
        proof = q.query(None,None)
        nodes += q.nodes
        sign,_,_ = c.check(r,BytesIO(proof))
        if sign==1:
            b,right = m,proof
        elif sign==-1:
            a,left = m,proof
        else:
            break
    if left is not None:
        stream.write(left)
    if right is not None:
        stream.write(right)
    assert analytic<=b
    return [a,b,analytic,nodes]


def verify(c,g,rmsbox,data,fp):
    a,b,analytic,nn = data
    assert -1<=a<b<=len(GRID[g])
    for idx,expected in [(a,-1),(b,1)]:
        if 0<=idx<len(GRID[g]):
            r,_ = budget(c,rmsbox,g,idx)
            sign,_,_ = c.check(r,fp)
            assert sign == expected
    if analytic>0:
        assert any(axes(c,budget(c,rmsbox,g,analytic-1)[0]))
    if analytic<len(GRID[g]):
        assert not any(axes(c,budget(c,rmsbox,g,analytic)[0]))


def report(rows,eligible):
    g = rng(ROOT+9010)
    w = np.concatenate([g.multinomial(n,[1/n]*n,size=10000) for n in (176,128)],1)
    for j,grid in enumerate(GRID):
        low,high,axis,_ = np.moveaxis(rows[:,:,j],2,0)
        n = eligible.sum()
        lo = (eligible[...,None]&(high[...,None]<=np.arange(len(grid)))).sum(1)
        up = (eligible[...,None]&(low[...,None]<np.arange(len(grid)))).sum(1)
        pred = (eligible[...,None]&(axis[...,None]<=np.arange(len(grid)))).sum(1)
        print('dose family',('signal','RMS')[j],'G',n,'wide brackets',((high-low>1)&eligible).sum(),
              'total LP nodes',rows[:,:,j,3].sum())
        a = lo.sum(0)/n
        b = up.sum(0)/n
        ax = pred.sum(0)/n
        level = np.flatnonzero(a>=.5)[0]
        print('median bracket open left closed right',grid[np.flatnonzero(b<.5)[-1]],grid[level])
        if len(rows)==304:
            den = w@eligible.sum(1)
            p = (w@lo)/den[:,None]
            q = (w@up)/den[:,None]
            vals = np.r_[grid,np.inf]
            left = np.r_[0.,grid]
            idxlo = (q<.5).sum(1)
            idxhi = (p<.5).sum(1)
            print('median grid bracket with paired 95% bootstrap, exploratory',
                  np.quantile(left[idxlo],.025),np.quantile(vals[idxhi],.975))
        print('dose, lower, upper, analytical necessary pass')
        pick = np.unique(np.r_[np.arange(0,len(grid),8),level+np.arange(-2,3),len(grid)-1])
        pick = pick[(pick>=0)&(pick<len(grid))]
        print(np.c_[grid,a,b,ax][pick].round(7))


def run(n,check):
    start = process_time()
    path = HERE/'dose.npz'
    seeds,w = models()
    with np.load(HERE/'main.npz') as f:
        s,box,truth = f['stats'],f['box'],f['counts'][:,:,:,0]
    g = (~s[:,:,0,0]&s[:,:,-1,0])[:n]
    rows = np.zeros((n,64,2,4),np.int32)
    fp = BytesIO()
    if check:
        with np.load(path) as f:
            rows = f['brackets']
            fp = BytesIO(f['proofs'].tobytes())
            assert np.array_equal(g,f['g'])
    for i,theta in enumerate(w[:n,0]):
        net = Network(theta)
        coeff = static_coeffs(theta)
        panel = draw(ROOT+i,64)
        v,delta = net.prepare(panel)
        for k in np.flatnonzero(g[i]):
            c = Case(coeff,panel[0][k,0],panel[1][k],panel[2][k])
            assert min(c.base)<=0
            widen(c)
            for family in [0,1]:
                if check:
                    verify(c,family,box[i],rows[i,k,family],fp)
                else:
                    rows[i,k,family] = find(c,v[k],net,box[i],family,fp)
                a,b = rows[i,k,family,:2]
                trials = ((.05,3),) if family else ((.125,0),(1.,1),(4.,2))
                for level,col in trials:
                    idx = int(np.flatnonzero(GRID[family]==level)[0])
                    if idx<=a:
                        assert truth[i,k,col]<=0
                    if idx>=b:
                        assert truth[i,k,col]>=0
        if i%32==31 or i==n-1:
            print('through',i,'CPU',round(process_time()-start,2),flush=True)
    if check:
        assert not fp.read()
        print('all minimum-dose bracketing proofs and axis thresholds verified')
    elif len(seeds)==n:
        save(path,brackets=rows,g=g,proofs=np.frombuffer(fp.getvalue(),np.uint8))
    report(rows,g)


if __name__ == '__main__':
    if 'report' in sys.argv:
        with np.load(HERE/'dose.npz') as z:
            report(z['brackets'],z['g'])
    else:
        run(3 if 'quick' in sys.argv else 304,'verify' in sys.argv)
