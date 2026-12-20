"""One gate only. Exact open interval bounds, an oracle site, and a site chosen by a positive pulse."""
import sys
from time import process_time
import numpy as np
from data import HERE,ROOT,Network,draw,models
from exact import Case,static_coeffs
from run import SPECS,save


def pulse(net):
    a,h = net.a,np.maximum(net.a,0.)
    loss = np.where(a>0,0.,np.inf)
    for _ in range(9):
        r = net.R@h
        loss += (1.+np.divide(r,a,out=np.zeros_like(a),where=a>0))**2
        h = np.maximum(0.,r)
    return loss.argmin()


def interval(c,k):
    # Signed inequalities require lo/ld < t < hi/hd. A zero denominator means unbounded.
    lo,ld,hi,hd = -1,0,1,0
    for m,(target,other) in enumerate(zip(c.opp,c.rivals)):
        p = c.z[k][m//9]
        b = c.o[target][k]-c.o[other][k]
        a = c.base[m]-b*max(0,p)
        if a<=0:
            if b<=0:
                return None
            x = -p*b-a
            if x*ld>lo*b:
                lo,ld = x,b
        elif b<0:
            x = p*b+a
            if x*hd<hi*(-b):
                hi,hd = x,-b
        if (ld and hd) and lo*hd >= hi*ld:
            return None
    return lo,ld,hi,hd


def win(c,k,limit,window):
    if window is None or limit==0:
        return False
    lo,ld,hi,hd = window
    if lo < -limit*ld:
        lo,ld = -limit,1
    if hi > limit*hd:
        hi,hd = limit,1
    if lo*hd>=hi*ld:
        return False
    t = [0]*c.d
    t[k] = lo*hd+hi*ld
    q = 2*ld*hd
    assert abs(t[k])<=q*limit and min(c.margins(t,q))>0
    return True


def report(gates,native,final,detector,free):
    print('by dose: success at a pulse-chosen gate, best single site in hindsight per learner,')
    print('any one site per quartet, full gated oracle, share of free repairs, later gains repaired')
    allone = gates.any(-1)
    for j,(_,_,name) in enumerate(SPECS['main']):
        use = allone[:,:,j]
        chosen = gates[np.arange(len(gates)),:,j,detector[:,j]]
        best = gates[:,:,j].sum(1).max(1)
        repair = ~native[:,:,j]&free[:,:,j]
        later = ~native[:,:,j]&final
        print(name,chosen.mean(),best.sum()/use.size,use.mean(),free[:,:,j].mean(),
              use[repair].mean(),use[later].mean() if later.any() else 'no later age')


def run(n):
    seeds,w = models()
    start = process_time()
    with np.load(HERE/'main.npz') as f:
        origin = f['stats'][:n,:,:,0]
        free = f['counts'][:n,:,:,0]>0
        box = f['box']
    gates = np.repeat(origin[...,None],16,axis=-1)
    detector = np.empty((n,6),int)
    for i,row in enumerate(w[:n]):
        p,x,y,_ = draw(ROOT+i,64)
        for h,theta in enumerate(row):
            co = static_coeffs(theta)
            idx = [(j,m) for j,(age,m,key) in enumerate(SPECS['main']) if age==h]
            detector[i,[j for j,m in idx]] = pulse(Network(theta))
            for k in np.flatnonzero(~origin[i,:,idx[0][0]]):
                c = Case(co,p[k,0],x[k],y[k])
                radius = [(j,c.radius(m or box[i])) for j,m in idx]
                for site in range(16):
                    w0 = interval(c,site)
                    if w0 is not None:
                        for j,r in radius:
                            gates[i,k,j,site] = win(c,site,r[site],w0)
        if i%64==63 or i==n-1:
            print('through',i,'CPU',round(process_time()-start,2),flush=True)
    assert not (gates.any(-1)&~free).any()
    report(gates,origin,origin[:,:,-1],detector,free)
    if n==len(seeds):
        save(HERE/'onegate.npz',gates=gates,native=origin,detector=detector,free=free)


if __name__=='__main__':
    if 'report' in sys.argv:
        with np.load(HERE/'onegate.npz') as z:
            report(z['gates'],z['native'],z['native'][:,:,-1],z['detector'],z['free'])
    else:
        run(2 if 'quick' in sys.argv else 304)
