"""Exploratory calibration control. Can simple reweighting rescue the low-order scorer?"""
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax
from evaluate import avg,show
from forecast import panels
from grids import tables
from intervene import choices,quartets,reversal
from model import END,forward,lookup,norm2,weights
from products import ce,fmt


def slope(a,b,y):
    """Maximize strict teacher agreement for a+t b, t >= 0, sweeping open intervals."""
    rows = np.arange(len(a))
    p,q = (v[rows,y,None]-v for v in (a,b))
    p[rows,y] = 1
    breaks = np.divide(-p,q,out=np.zeros_like(p),where=q!=0)
    lo = np.maximum(0,np.max(np.where(q>0,breaks,-np.inf),axis=1))
    hi = np.min(np.where(q<0,breaks,np.inf),axis=1)
    ok = (hi>lo) & (~((p<=0)&(q==0)).any(1))
    lo,hi = lo[ok],hi[ok]
    if not len(lo):
        return 0.,0
    knots = np.unique(np.r_[lo,hi,np.inf])
    points = knots[:-1]+np.where(np.isfinite(knots[1:]),np.diff(knots)/2,1.)
    count = np.searchsorted(np.sort(lo),points)-np.searchsorted(np.sort(hi),points)
    j = count.argmax()
    t = points[j]
    assert ((a+t*b).argmax(1)==y).sum()==count[j]
    return t,count[j]


def temperature(z,y):
    key = z[np.arange(len(z)),y].mean()
    def derivative(t):
        return (z*softmax(z*t,axis=1)).sum(1).mean()-key
    if derivative(0)>=0:
        return 0.
    if derivative(256)<=0:
        return 256.
    return brentq(derivative,0,256)


def candidate(tab,x,choice):
    _,c,b,t = choice
    u,g = lookup(tab,x*c)
    return u+(b-1)*tab[0]+t*(g-u)


def equal_dose(f,g,h):
    v,w = f-g,f-h
    a,b = np.sqrt(norm2(v)),np.sqrt(norm2(w))
    def shorten(x,n):
        return x*np.divide(np.minimum(a,b),n,out=np.zeros_like(n),where=n>0)[:,None]
    v,w = shorten(v,a),shorten(w,b)
    np.testing.assert_allclose(norm2(v),norm2(w),atol=1e-9)
    return f-v,f-w


def calibration(w,tab):
    x = np.random.default_rng(967230).normal(size=(16384,10))
    f = forward(w,x)
    teacher = f.argmax(1)
    y = (-x).argsort(1)[:,1]
    best = {'G':(0,1.,1.,1.)}
    for c in (1.,.6,.8,1.2,1.4,1.7,2.,2.5):
        u,g = lookup(tab,x*c)
        keep = (g.argmax(1)==teacher).sum()
        if c==1:
            best['G'] = (keep,c,1.,1.)
        if keep>best.get('dilate',(-1,))[0]:
            best['dilate'] = (keep,c,1.,1.)
        for b in (1.,0.,.5,1.5,2.,-1.):
            t,count = slope(u+(b-1)*tab[0],g-u,teacher)
            if c==1. and b==1.:
                best['slope'] = (count,c,b,t)
            if count>best.get('all',(-1,))[0]:
                best['all'] = (count,c,b,t)
    out = {}
    for tag,choice in best.items():
        g = candidate(tab,x,choice)
        # Agreement tuning fixes direction. Match overall amplitude by least squares to f.
        scale = 1. if tag=='G' else max(1e-12,(g*f).sum()/(g*g).sum())
        g *= scale
        z = np.vstack([f-np.roll(f-g,j,1) if j else g for j in range(10)])
        out[tag] = choice,scale,temperature(g,y),temperature(z,np.tile(y,10))
    return out,temperature(f,y)


def evaluate(name,x,xx,target):
    tab = tables(10,name,END)['G']
    w = weights(name)
    fit,baseT = calibration(w,tab)
    rank = (-x).argsort(1)
    y = rank[:,1]
    f = forward(w,x)
    r = forward(w,xx)
    out = {}
    for tag,(choice,a,temp,trot) in fit.items():
        g = a*candidate(tab,x,choice)
        h = a*candidate(tab,xx,choice)
        z = choices(f,g,rank)
        rev = reversal(r,h,target)
        miss = f.argmax(1)!=y
        cal = sum(ce(trot*(f-np.roll(f-g,j,1) if j else g),y) for j in range(10))/10
        out[tag] = dict(f=z['f'],acc=z['g'],rot=z['rot'],agree=1-z['flip'],
                        wrongAgree=miss*(1-z['flip']),wrong=miss,
                        MSE=norm2(f-g)/norm2(f).mean(),
                        calF=ce(baseT*f,y),calG=ce(temp*g,y),calRot=cal,
                        clamp=(abs(x*choice[1])>4.5).any(1),
                        R=rev['G'],RF=rev['F'],Rrot=rev['rot'])
        if tag=='G':
            base_g,base_h = g,h
        if tag=='all':
            ok = ~out[tag]['clamp']
            out[tag]['validGain'] = ok*(z['g'].astype(float)-out['G']['acc'])
            for label,v,s in zip(('base','fit'),equal_dose(f,base_g,g),equal_dose(r,base_h,h)):
                dose = choices(f,v,rank,False)
                cut = reversal(r,s,target)
                out[tag].update({label:dose['g'].astype(float),label+'Sh':dose['rot'],
                                 label+'R':cut['G'].astype(float),label+'RSh':cut['rot']})
        print('fit',name,tag,'count,c,b,t',*choice,'scale',a,'temps F G rot',baseT,temp,trot)
    return out


def display(name,rows,m):
    for tag,z in rows.items():
        print('rescale',name,tag,show(z,'f acc rot agree MSE calF calG calRot clamp'),
              'agree if wrong',fmt(z['wrongAgree'],z['wrong']),
              'acc gain over G',fmt(z['acc'].astype(float)-rows['G']['acc']),
              'rot-acc',fmt(z['rot']-z['acc']),
              'R7',show(z,'RF R Rrot',m),'Rrot-R',fmt(m*(z['Rrot']-z['R']),m),flush=True)
        if tag=='all':
            print('matched',name,show(z,'base fit baseSh fitSh'),show(z,'baseR fitR baseRSh fitRSh',m),
                  'fit-base',fmt(z['fit']-z['base']),'R',fmt(m*(z['fitR']-z['baseR']),m),
                  'full fit gain when unclamped',fmt(z['validGain'],1.-z['clamp']),flush=True)


if __name__=='__main__':
    x = panels(10,32768)
    xx,target,m = quartets(10,7,8192)
    out = []
    for name in sys.argv[1:]:
        z = evaluate(name,x,xx.reshape(-1,10),target)
        display(name,z,m)
        out.append(z)
    display('equal-model',{key:avg([r[key] for r in out]) for key in out[0]},m)
