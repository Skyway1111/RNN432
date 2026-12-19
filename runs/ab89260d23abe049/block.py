"""s2 has two ways to stop a repeated promotion. Restrict both edits to twelve edges."""
from copy import copy
from fractions import Fraction
import sys

import numpy as np

from base import mat, run, zoo
from causal import ORDER, labels, score
from controls import panel, stages
from forecast import Cut, dot, rms
from veto import select

J = 15
I = np.array([0,3,6])


def edge(w,delta,ids):
    return mat(delta[...,ids],w.R[:,ids])


def interventions(c, wanted=I):
    """Neural changes only on edges into the requested rows of the last update."""
    y = labels(c)
    orig = score(c,0,y)
    w,q = c.w,c.q
    h = c.c[:,:,None]+ORDER*c.d[:,:,None]
    base = mat(h,w.R)[:,:,:,None]+c.ends[:,None,None,:,None]*w.a
    z0 = mat(base.clip(0.),w.O)
    act = c.e[:,0,None]
    # d* on low only, inverse boost on high only.
    charge = np.broadcast_to(ORDER[0]*act,h[:,0].shape)
    cuts = edge(w,-charge,I)
    src = (h[:,0,:,J]-h[:,1,:,J])[...,None]*w.R[:,J]
    p = edge(w,abs(act)+charge,I)
    m = edge(w,abs(act)-charge,I)
    b = edge(w,np.broadcast_to(2**.5*abs(act),charge.shape),I)
    a = np.arange(len(q.a))
    target = dict(D=orig.D(),G0=orig.g()[:,0],G1=orig.g()[:,1])
    for arm,change in dict(K=cuts,P=p,Z=src,B=p+src,M=m+src,C=b+src).items():
        branch = int(arm!='K')
        pre = base[:,branch][...,wanted]
        update = (pre+change[...,None,wanted]).clip(0.) - pre.clip(0.)
        z = z0[:,branch]+mat(update,w.O[:,wanted])
        v = z[a,:,:,q.a]-z[a,:,:,q.b]
        g = ((v[:,0,1]-v[:,1,1])-(v[:,0,0]-v[:,1,0]))/2
        good = (z>=np.take_along_axis(z,y[:,branch,:,:,None],axis=-1)).sum(-1)==1
        lost = orig.correct[:,branch].mean(1)-good.mean(1)
        target[arm] = (g-orig.g()[:,branch])*(2*branch-1)
        target[arm+'L'],target[arm+'H'] = lost.T
    target['inter'] = target['B']-target['Z']-target['P']
    return target


def bound(w):
    """Exact preactivation derivative bounds after unit 15 turns on."""
    assert w.a[J]>0 and (w.a[I]<0).all()
    out = []
    for i in I:
        products = [Fraction(float(a))*Fraction(float(r)) for a,r in zip(w.a,w.R[i])]
        lam = -products.pop(J)
        below = lam - sum(max(v,0) for v in products)
        above = lam - sum(min(v,0) for v in products)
        assert below>0
        out.append([float(lam),float(below),float(above)])
    return np.array(out).T


def crossing(w,q,h,lam,lo,hi):
    a,b = w.a,mat(h,w.R)
    xl = q.low[:,3,None,None]
    onset = -b[:,:,J,None]/a[J]

    def pre(x):
        # Can evaluate one x per gate, order and prefix.
        state = (b[:,:,None]+x[...,None]*a).clip(0.)
        return dot(state,w.R[I])+xl*a[I]
    margin = pre(onset).clip(0.)
    lower = onset + margin/hi
    upper = onset + margin/lo
    approx = onset + margin/lam
    assert pre(upper).max()<1.e-9
    assert np.min(np.where(margin>0,pre(lower),0))>-1.e-9
    left,right = lower,upper
    for _ in range(31):
        x = (left+right)/2
        closed = pre(x)<=0
        right,left = np.where(closed,x,right),np.where(closed,left,x)
    root = .5*(left+right)
    task = q.m[:,None,None] + (q.m[:,None,None]-xl)*abs(a[I])/lam
    def avg(x):
        return q.p @ x.mean((1,2))
    err = abs(root-approx)
    assert np.all(err <= np.maximum(approx-lower,upper-approx)+1e-12)
    values = [avg(abs(onset-q.m[:,None,None])),avg(margin==0),avg(root-onset),avg(upper-lower),
              avg(err),avg(abs(task-root)),avg(abs(root-q.m[:,None,None]))]
    print('threshold: mean |onset−M|, already shut at onset, mean post-onset width, bound span,',
          'MAE local, task, instant M', *(f'{v:.9g}' for v in values))
    return root,approx,task


def dose(w,q):
    lam,lo,hi = bound(w)
    j,r,gain = select(w)
    assert j==J and set(r)==set(I)
    print('s2 gain',gain,'i, -Rij*aj/|ai|, bounds on -du_i/dx9 over x9>=source onset')
    for i,l,u,v in zip(I,lam,lo,hi):
        print(i,l/abs(w.a[i]),u,v)
    h = run(w,q.x)
    root,pred,task = crossing(w,q,h,lam,lo,hi)
    b = mat(h,w.R)
    print('x9=M+t*(M-L10)/A: t, final L gate open, classification error local/task/instant, G0 G1 P Z B')
    for t in [0.,.1,.25,.5,.75,.9,1.,1.1,1.25,1.5,2.,5.,10.]:
        v = copy(q)
        v.high = q.high.copy()
        v.high[:,2] = x = q.m + t*(q.m-q.low[:,3])/gain
        actual = (mat((b+x[:,None,None]*w.a).clip(0.),w.R[I])+q.low[:,3,None,None]*w.a[I])>0
        test = x[:,None,None]
        once = test>=-b[:,:,J,None]/w.a[J]
        assert not np.any(once & ((test<root)!=actual))
        c = Cut(w,v,2,h,np.ones(16))
        out = interventions(c)
        errors = [q.p @ v.mean((1,2)) for v in (actual,actual!=(test<pred),actual!=(test<task),actual)]
        print(t, *(f'{v:.6f}' for v in [*errors,*(q.p @ out[k] for k in ['G0','G1','P','Z','B'])]))


def report(w,qs,ids=I):
    obs = [interventions(stages(w,q,rms(w))[0],ids) for q in qs]
    mass = np.concatenate([q.mass for q in qs])
    d = np.concatenate([v['D'] for v in obs])
    def stat(key):
        z = np.concatenate([v[key] for v in obs])
        scale = d if len(key)==1 or key=='inter' else np.ones_like(d)
        theta = (mass@z)/(mass@scale)
        se = (mass*(z-theta*scale)).std(ddof=1)/np.sqrt(len(d))/(mass*scale).mean()
        return theta,se
    for k in ['K','P','Z','B','M','C','inter','KL','KH','BL','BH','ML','MH','CL','CH']:
        theta,se = stat(k)
        print(k,f'{theta:.7f}',f'{se:.7f}',end='  ')
    print()


def residual(w,q):
    """Check cancellation in the signed mean when both later inputs are high."""
    c = stages(w,q,rms(w))[0]
    h = c.c[:,:,None]+ORDER*c.d[:,:,None]
    pre = mat(h,w.R)[:,:,:,None]+c.ends[:,None,None,:,None]*w.a
    off = (pre[:,1,:,0][:,:,I]<=0).all((1,2))
    assert (pre[off,1][...,I]<=0).all()
    v = pre.clip(0.)
    u = (v[:,:,0]-v[:,:,1])/2
    pieces = (u[:,:,1]-u[:,:,0])*q.read(w)[:,None]
    g = pieces.sum(-1)
    np.testing.assert_allclose(g,score(c,0,labels(c)).g(),atol=1.e-10)
    print('Final s2 joint three gates off for both orders, mean |G0|, |G1|, |G1| given off,',
          'sum mean absolute individual G1 terms',
          *(f'{x:.7f}' for x in [q.p@off, q.p@abs(g[:,0]), q.p@abs(g[:,1]),
                                 (q.p*off)@abs(g[:,1])/(q.p@off),q.p@abs(pieces[:,1]).sum(1)]))


if __name__ == '__main__':
    quick = '--smoke' in sys.argv
    qs = [panel(s,128 if quick else 8192,8) for s in ((936013,) if quick else (936210,936211))]
    print('Fixed receiver block {0,3,6}, ratio and prefix SE. K erase d on low. High P boost, Z source, B both, M mirror+source, C equal norm shift+source. L/H accuracy losses.')
    for t in [65536,131072,1048576]:
        w = zoo('s2',t)
        print('s2',t)
        report(w,qs)
    print('Matched block into 3 other strong readout rows')
    alt = np.setdiff1d(np.arange(16),I)
    sham = alt[np.argsort(-w.O[:8,alt].std(0))[:3]]
    print(sham)
    report(w,qs,sham)
    for q in qs:
        residual(w,q)
        dose(w,q)
