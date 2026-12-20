"""Direct counterexamples and independent fractional witnesses at infeasible roots."""
from warnings import catch_warnings,filterwarnings
from time import process_time
import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from data import HERE, ROOT, Network, draw, models
from exact import Case, mul, static_coeffs
from restrict import bounds,signed_check
from run import SPECS


def fractional(case,r):
    """Use all six columns per gate, even duplicates, and a separate public LP API."""
    d = len(r)
    knots = [[-t,t,*[min(t,max(-t,-v)) for v in row]] for t,row in zip(r,case.z)]
    h = [[[max(z+offset,0) for offset in ks] for z in row] for row,ks in zip(case.z,knots)]
    rows = []
    for j,(a,b) in enumerate(zip(case.opp,case.rivals)):
        rows.append([[(y-x)*v/case.den for v in unit[j//9]]
                     for unit,x,y in zip(h,case.o[a],case.o[b])])
    m = np.reshape(rows,(36,6*d))
    aeq = np.kron(np.eye(d),np.ones((1,6)))
    with catch_warnings():
        filterwarnings('ignore','Unrecognized options detected',OptimizeWarning)
        sol = linprog(np.r_[np.zeros(6*d),-1.],A_ub=np.c_[m,np.ones(36)],b_ub=np.zeros(36),
                      A_eq=np.c_[aeq,np.zeros(d)],b_eq=np.ones(d),method='highs',
                      bounds=[(0,1)]*(6*d)+[(None,None)],options={'threads':1,'parallel':False})
    assert sol.success
    den = 1<<42
    x = np.rint(np.clip(sol.x[:-1],0.,1.).reshape(d,6)*den).astype(np.int64)
    x[np.arange(d),x.argmax(1)] += den-x.sum(1)
    assert x.min()>=0 and (x.sum(1)==den).all()
    mix = x.tolist()
    values = []
    for c,a in enumerate(case.labels):
        neurons = [mul(unit[c],alpha) for unit,alpha in zip(h,mix)]
        logits = [mul(neurons,row) for row in case.o]
        values.extend([logits[a]-v for j,v in enumerate(logits) if j!=a])
    real = case.margins([mul(alpha,k) for alpha,k in zip(mix,knots)],den)
    assert min(real)<=0
    return min(values)/(case.den*den),min(real)/(case.den*den)


def gaps(mode,ws):
    with np.load(HERE/(mode+'.npz')) as f:
        m = f['counts']
        box = f['box']
        scale = f['details'][...,5]
    choose = (m[...,1]==9)|(m[...,0]==0)
    assert not np.any((m[...,0]<0)&(m[...,1]==0))
    hits = np.zeros(choose.shape[-1],int)
    lower = []
    for i in np.flatnonzero(choose.any((1,2))):
        q = draw(ROOT+(4000 if mode=='repeat' else 0)+int(i),64)
        for j,k in np.argwhere(choose[i]):
            age,s,name = SPECS[mode][k]
            c = Case(static_coeffs(ws[i,age]),q[0][j,0],q[1][j],q[2][j])
            r = c.radius(s or box[i])
            relax,actual = fractional(c,r)
            if relax>0:
                hits[k] += 1
            lower.append([relax/scale[i,j,k],actual/scale[i,j,k]])
    print(mode,'impossible after splitting',choose.sum((0,1)),'positive fractional witnesses',hits)
    print('smallest relaxed gap/Q, largest barycenter true gap/Q',
          np.min(lower,0)[0],np.max(lower,0)[1])
    assert np.array_equal(choose.sum((0,1)),hits)


def show(net,v,truth):
    z = net.live(v)
    a,b = truth[:2]
    other = np.max(np.delete(z,[a,b],axis=1),axis=1)
    pair = z[np.arange(4),truth]-z[np.arange(4),truth[[1,0,3,2]]]
    rival = z[np.arange(4),truth]-other
    print('choices',z.argmax(1),'pair',pair,'outsider',rival,'D,T',pair.mean(),
          pair.mean()-min(pair.min(),2*rival.min()))
    return z


def examples(seeds,ws):
    with np.load(HERE/'main.npz') as f:
        stats = f['stats']
        detail = f['details']
    with np.load(HERE/'restrict.npz') as f:
        a,shifts = f['flags'],f['fixed']
    gain = (~stats[:,:,0,0])&stats[:,:,-1,0]
    good = gain&(a[:,:,0]>0)&(detail[:,:,1,4]<detail[:,:,1,2]-.1)
    bad = gain&(a[:,:,5]>0)&(detail[:,:,1,1]>.1)
    i = np.flatnonzero(good.any(1)&bad.any(1))[0]
    data = draw(ROOT+int(i),64)
    net = Network(ws[i,0])
    v,delta = net.prepare(data)
    for condition in (good,bad):
        j = int(np.flatnonzero(condition[i])[0])
        print('model',seeds[i],'PCG64',ROOT+i,'row',j,'indices zero-based')
        y = data[2][j]
        print('prefix',data[0][j,0],'H,L',data[1][j],'targets',y)
        c = Case(static_coeffs(ws[i,0]),data[0][j,0],data[1][j],y)
        r = c.radius(8)
        before = show(net,v[j],y)
        print('K at d1 and free',detail[i,j,1,3:5])
        if condition is good:
            lo,hi = bounds(c,r,0)
            f = shifts[i,j]
            gap = signed_check(c,lo,hi,0,f)
            assert gap>0
            t = f*np.where(f>=0,[b/(1<<c.E) for b in hi],[-b/(1<<c.E) for b in lo])
            print('constant logit offsets implemented by real drive translation',t)
            print('box radius',delta[j])
            after = show(net,v[j]+t,y)
            dz = after-before
            np.testing.assert_allclose(dz,np.tile(dz[0],(4,1)),atol=1.e-10)
            print('common score change over all four contexts',dz[0])
            print('exact verified min gap',gap)
        else:
            # Only high cells 0 and 2, prove failure despite favorable D.
            ub = c.bound([-s for s in r],r,[c.pair[0],c.pair[2]],[1.,1.])
            assert ub<=0
            z = v[j]
            weights = net.O[y[0]]-net.O[y[1]]
            t = np.sign(weights*(z[0]-z[2]))*delta[j]
            out = net.live(z,t)
            achieved = (out[0,y[0]]-out[0,y[1]]+out[2,y[1]]-out[2,y[0]])/2
            assert abs(achieved-ub)<1.e-10
            print('upper bound on mean signed high-order contrast',ub,'attained',achieved)


if __name__=='__main__':
    start = process_time()
    seeds,ws = models()
    np.set_printoptions(precision=13,linewidth=180)
    examples(seeds,ws)
    gaps('main',ws)
    gaps('repeat',ws)
    print('CPU',round(process_time()-start,3))
