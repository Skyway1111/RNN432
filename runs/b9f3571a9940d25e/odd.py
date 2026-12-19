"""Odd shared signal with the same label geometry and subset powers but zero linear term."""
from math import asin, atan, exp, pi, sqrt
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erf, ndtri
import torch as th
from az.field import unpack
from az.zoo import flat

from audit import COLUMNS
from core import BATCH, FIRST, Group, base, generator, keys, rate, setup, split, state, update
from evaluate import PANELS, SIZES, load, logits, observations, output, panel, sign
from force import integrate, orbit
from forecast_report import cross, scale
from report import interval


def cutoff():
    mean = 12*atan(1/sqrt(2))/pi**1.5
    density = lambda v: 6*v*exp(-v*v/2)/sqrt(2*pi)*erf(v/sqrt(2))**2
    check = quad(density,0,np.inf,epsabs=1e-13,epsrel=1e-13)[0]
    m = brentq(lambda z: quad(density,0,z)[0]-mean/2,0,6,xtol=5e-15)
    # Independent quantile integral in the marginal of the winning magnitude.
    prob = erf(m/sqrt(2))**3
    inverse = lambda u: ndtri((1+u**(1/3))/2)
    residual = quad(inverse,0,prob,epsabs=1e-11,epsrel=1e-11)[0]-quad(
        inverse,prob,1,epsabs=1e-11,epsrel=1e-11)[0]
    assert abs(check-mean)<1e-12 and abs(residual)<1e-9
    print('max abs mean, threshold, Pr same as O, residual signed moment',mean,m,prob,residual)
    return m


def radial(m):
    lo,knot = 1/sqrt(3),1/sqrt(2)
    def density(q):
        if q>=knot:
            return 3.
        return 3*(4*asin(q/sqrt(1-q*q))/pi-1)
    def gain(radius):
        a = .5*radius**2
        return 1-2*exp(-a)*(1+a)
    def integrate_q(f):
        return quad(lambda q:density(q)*f(q),lo,1,points=[knot],epsabs=1e-12,epsrel=1e-12)[0]
    assert abs(integrate_q(lambda q:1)-1)<1e-12
    strength = sqrt(integrate_q(lambda q:gain(m/q)**2))
    radius = brentq(lambda r:gain(r)-strength,0,6)
    # Independent tilt check using the unnormalized radial density r^3 exp(-r²/2).
    mass = quad(lambda r:r**3*exp(-.5*r*r),0,radius)[0]
    assert abs(mass-1-strength)<1e-12
    print('J rms-matched angular gain, radius, linear power', strength,radius,
          strength**2*(12*atan(1/sqrt(2))/pi**1.5)**2/18)
    return radius,strength


def source(x,m,r):
    y,z,_,_,idx = base(x)
    u = th.eye(3)
    d,t = (u[y]+u[z])/2-1/3,(u[y]-u[z])/2
    o = th.where(z==idx[:,-1],1.,-1.)[:,None]*d
    highest = x.abs().amax(1).double()
    v = th.where(highest[:,None]<m,o,-o)
    goals = dict(OY=v+t,OZ=v-t)
    if r:
        j = th.where((x.double().square().sum(1)<r*r)[:,None],o,-o)
        goals.update(OJY=j+t,OJZ=j-t)
    return goals,int((highest<m).sum()),int((highest==m).sum())


def train(seed,m,r,check=False):
    rng = generator(seed+1_000_000)
    arms = ['OY','OZ']+(['OJY','OJZ'] if r else [])
    group = [Group(arms,d,3,seed) for d in (4,16)]
    if check:
        ref = [state(d,3,seed) for d in (4,16)]
    counts = np.zeros(2,dtype=np.int64)
    for j in range(64 if check else 512):
        x = th.randn(BATCH,3,generator=rng)
        goals,npos,tied = source(x,m,r)
        counts += npos,tied
        for d,pair in zip((4,16),group):
            pair.step(rate(d,j),x,None,goals)
        if check:
            # Recompute V from the excluded absolute winner and the median in Gaussian units.
            e = th.eye(3)
            a = x.abs().argmax(1)
            orient = x[th.arange(len(x)),a].sign()
            y = x.median(1).indices
            delta = e[y]-.5*(1-e[a])
            v = .5*(e[a]-1/3)*orient[:,None]*th.where(x.abs().amax(1).double()<m,1.,-1.)[:,None]
            th.testing.assert_close(goals['OY'],v+delta,atol=1e-7,rtol=0)
            th.testing.assert_close(goals['OZ'],v-delta,atol=1e-7,rtol=0)
            if r:
                extra = .5*(e[a]-1/3)*orient[:,None]*th.where(x.double().norm(dim=1)<r,1.,-1.)[:,None]
                th.testing.assert_close(goals['OJY'],extra+delta,atol=1e-7,rtol=0)
                th.testing.assert_close(goals['OJZ'],extra-delta,atol=1e-7,rtol=0)
            for d,pair,stock in zip((4,16),group,ref):
                update(stock,rate(d,j),x,'OY',goals['OY'])
                np.testing.assert_array_equal(flat(pair.nets['OY']),flat(stock[0]))
    return [np.stack([flat(net) for net in pair.nets.values()]).astype('f') for pair in group],counts


def run(count,j_count,dest):
    m = cutoff()
    r,_ = radial(m)
    assert 0<=j_count<=count
    start = time.process_time()
    results = []
    for i in range(count):
        results.append(train(FIRST+i,m,r if i<j_count else None))
        if (i+1)%4==0:
            print('V progress',i+1,'cpu_s',round(time.process_time()-start,3),flush=True)
    a = {f'w{d}':np.stack([b[0][idx][:2] for b in results]) for idx,d in enumerate((4,16))}
    if j_count:
        a.update({f'j{d}':np.stack([b[0][idx][2:] for b in results[:j_count]]) for idx,d in enumerate((4,16))})
    counts = np.stack([r[1] for r in results])
    np.savez_compressed(dest,**a,counts=counts)
    print('V, J training',len(counts),j_count,'batches per start 512, V same sign as O and ties',counts.sum(0))


def forecast(root,dest):
    # Replace r by its exact radius-weighted conditional mean. R chi3, weighted R gives chi4.
    m = cutoff()
    designs = [orbit(3,seed,8640) for seed in (947903,947913)]
    out = {}
    factors = []
    for x,q in designs:
        s = .5*m*m*np.sum(x*x,axis=1)/(np.abs(x).max(1)**2)
        a = 1-2*np.exp(-s)*(1+s)
        q[2] *= a[:,None]
        print('integrated V radial multiplier mean, rms',a.mean(),np.sqrt(np.mean(a*a)))
        factors.append(np.mean(a*a))
    out['rms'] = np.sqrt(np.mean(factors))
    for d in (4,16):
        init = np.load(root/f'force{d}_3.npz')['w0'][:40]
        g = np.stack([[integrate(unpack(w,d,3),p)[5] for p in designs] for w in init])
        out[f'g{d}'] = g
        print('V force',d,g.shape,sha256(g.tobytes()).hexdigest())
    np.savez_compressed(dest,**out)


def angular(root,trained,count):
    f = np.load(root/'vforce.npz')
    d2,o2,calls = [],[],[]
    for d in (4,16):
        ref = np.load(root/f'force{d}_3.npz')['g'][:count]
        v,o,e,t = f[f'g{d}'][:count],ref[:,:,5],ref[:,:,0],ref[:,:,1]
        d2.append(cross(v,v))
        o2.append(cross(o,o))
        print('d',d,'initial RMS V/O',scale(cross(v,v),cross(o,o)),
              'E/O',scale(cross(e,e),cross(o,o)),'T/O',scale(cross(t,t),cross(o,o)))
        weights = np.load(root/f'weights{d}_3.npz')['w'][:count].astype(float)
        look = lambda p: weights[:,[keys(3).index((p+q,512)) for q in 'YZ']]
        true = look('O')-trained[f'w{d}']
        other = (np.sign(true).sum(0)-np.sign(true))/(count-1)
        joint = (o-v).mean(1)[:,None,:]
        models = [joint,o.mean(1)[:,None,:],other,look('O')-look('U'),look('O')-look('B')]
        print('sign wO-wV Y,Z average: O-V force, O force, other-start majority, actual O-U, actual O-B')
        for name,sl in split(d,3).items():
            scores = np.stack([sign(true[:,:,sl],p[:,:,sl]).mean(1) for p in models])
            if name=='all':
                calls.append(scores)
            print(d,name,' '.join(f'{x:.5f}' for x in scores.mean(1)))
    num,den = np.mean(d2,0),np.mean(o2,0)
    print('RMS V/O pooled',scale(num,den),'expected <.20 and <angular rms',float(f['rms']))
    main,*others = np.mean(calls,0)
    print('pooled predicted contrast sign expected >.65',interval(main))
    for control,score in zip(('O','other-start','actual O-U','actual O-B'),others):
        print('contrast sign minus',control,interval(main-score))


def evaluate(root,file,observations_path,raw_path):
    radial(cutoff())
    data,v = load(observations_path),np.load(file)
    count = len(v['counts'])
    print('Odd sham V paired n',count,'from',FIRST,'same sign, ties',v['counts'].sum(0))
    angular(root,v,count)
    metrics = COLUMNS+('move','Yscale','Ycey','Zcez')
    scores,raw = {},{}
    arms = 'VJ' if 'j4' in v else 'V'
    for d in (4,16):
        base0 = np.load(root/f'weights{d}_3.npz')['w'][:count,0].astype(float)
        for p in arms:
            w = v[('w' if p=='V' else 'j')+str(d)].astype(float)
            results = []
            for test in PANELS:
                x,y,z,yr = [arr[:SIZES[512]] for arr in panel(3,test)]
                measures = []
                for init,(a,b) in zip(base0,w):
                    h = logits(unpack(init,d,3),x).argmax(1)
                    cell = observations(3,y,yr,h,*[output(unpack(u,d,3),x,y,z) for u in (a,b)])
                    cell.update({'s'+name:sign((a-init)[sl],(b-init)[sl]) for name,sl in split(d,3).items()})
                    measures.append([cell[k] for k in metrics])
                results.append(measures)
            raw[f'{d}_3_{p}'] = np.array(results)[:,:,:len(COLUMNS)].transpose(2,0,1)
            scores[d,p] = np.mean(results,0)
        for p in 'HOUB':
            scores[d,p] = np.stack([data[d,3,512,p][k][:,:count].mean(0) for k in metrics],1)
    np.savez_compressed(raw_path,**raw)
    print('V columns',' '.join(metrics))
    for d in (4,16):
        for p in 'HOUB'+arms:
            print(d,p,len(scores[d,p]),' '.join(f'{v:.5f}' for v in scores[d,p].mean(0)))
    for a,b in ('OV','VH','VU','VB')+(('JV','OJ') if 'J' in arms else ()):
        size = min(len(scores[4,a]),len(scores[4,b]))
        diff = np.mean([scores[d,a][:size]-scores[d,b][:size] for d in (4,16)],0)
        for k,values in zip(metrics,diff.T):
            point,l,h = interval(values)
            note = ''
            if a in 'OJ' and b=='V' and k in ('sall','c'):
                threshold = {'O':(.05,.04),'J':(.02,.015)}[a][k=='c']
                note = f' >{threshold} '+('PASS' if point>threshold else 'MISS')
            print(f'{a}-{b} {k} {point:.6f} [{l:.6f},{h:.6f}]'+note)
        if b=='V':
            for d in (4,16):
                for k in ('sall','c','f','Yy'):
                    j = metrics.index(k)
                    v0,l,h = interval(scores[d,a][:size,j]-scores[d,b][:size,j])
                    print(f'post hoc d{d} {a}-{b} {k} {v0:.6f} [{l:.6f},{h:.6f}]')


if __name__ == '__main__':
    setup()
    if sys.argv[1]=='pilot':
        m = cutoff()
        r,_ = radial(m)
        train(0,m,r,True)
        print('V and J from Gaussian median and excluded slot verified, stock optimizer exact 64 V-Y steps')
        start = time.process_time()
        train(1,m,r)
        print('V/J pilot cpu_s',round(time.process_time()-start,3))
    elif sys.argv[1]=='train':
        run(int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
    elif sys.argv[1]=='forecast':
        forecast(*map(Path,sys.argv[2:]))
    else:
        evaluate(*map(Path,sys.argv[2:]))
