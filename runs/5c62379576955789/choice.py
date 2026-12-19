"""Hard-label imitation. Each term has a fixed arity on the original Gaussian input."""
import os
from pathlib import Path
import subprocess
import sys
from time import process_time

import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from scipy.special import ndtr

from triples import FIT, SAVE, Results, answer, digest, normal, stamp, weights

BASE = 'da647576ef78d351aca2fef97c833783fdfcd47a'
FOLDER = 'runs/f3d07790fbea32db/'
PARENT = SAVE/'pair'
PARENT.mkdir(exist_ok=True)
git = ['git']
if 'RNN432_DB' in os.environ:
    common = Path(os.environ['RNN432_DB']).parent
    if (common/'objects').is_dir():
        git += ['--git-dir',str(common)]
for name in ('data.py','learn.py','student.py','edge.cpp'):
    p = PARENT/name
    source = subprocess.check_output(git+['show',BASE+':'+FOLDER+name])
    if not p.exists() or p.read_bytes()!=source:
        p.write_bytes(source)
sys.path.insert(0,str(PARENT))
from data import choices
from learn import scores, pin
from student import Design

I,J = np.where(~np.eye(10,dtype=bool))
MU = 1/np.sqrt(2*np.pi)
CLIP = MU*(1-np.exp(-.8**2/2))+.8*ndtr(-.8)
METHODS = ('T','W','C')
PANEL = ((1923000,65536),(1924000,131072),(1925000,65536),(1926000,65536))
LABELS = ('A','R','Q','wrongMass','false','sameWrong','differentWrong')


def triple(a,b):
    return a[:,I]*b[:,J]*(b.sum(1,keepdims=True)-b[:,I]-b[:,J])


def raw(x,method):
    u = np.maximum(x,0)
    if method=='T':
        a,b = u-MU,np.minimum(u,.8)-CLIP
        return np.hstack((triple(a,b),triple(b,a)))
    if method=='W':
        return np.hstack((np.maximum(u[:,I]-u[:,J]-.5,0),
                          np.minimum(u[:,I],.75*u[:,J])))
    if method=='C':
        s = u[:,:,None]
        q = np.clip(5*(u[:,None,:]/np.where(s>0,s,1)-.9),0,1)*(s>0)
        q[:,np.arange(10),np.arange(10)]=0
        return u[:,I]*q[:,I,J]*np.minimum(q.sum(2)[:,I]-q[:,I,J],1)
    raise KeyError(method)


def features(x,method):
    out = np.empty((len(x),raw(x[:1],method).shape[1]))
    for i in range(0,len(x),4096):
        out[i:i+4096] = raw(x[i:i+4096],method)
    return out


def fit(z,f,y,steps=20,ridge=.001):
    n,d = f.shape
    rms = np.maximum(.0001,np.sqrt(np.einsum('ij,ij->j',f,f)/n))
    rows = np.arange(n)

    def objective(v):
        h = z+f@(v.reshape(d,10)/rms[:,None])
        h -= h.max(1,keepdims=True)
        l = -h[rows,y].sum()
        np.exp(h,out=h)
        p = h.sum(1,keepdims=True)
        l += np.log(p).sum()
        h /= p
        h[rows,y]-=1
        return l/n+.5*ridge*(v@v),(f.T@h/(n*rms[:,None])).ravel()+ridge*v

    v,l,log = fmin_l_bfgs_b(objective,np.zeros(10*d),maxiter=steps,factr=1e5,pgtol=1e-6)
    assert np.isfinite(v).all()
    return v.reshape(d,10)/rms[:,None],(log['nit'],log['warnflag'],l,np.max(abs(log['grad'])))


def thresholds(z,sort,a):
    """Above this additive sorter coefficient the correct answer wins."""
    r = np.arange(len(z))
    gap = sort[r,a,None]-sort
    gap[r,a] = 1
    assert (gap>0).all()
    u = (z-z[r,a,None])/gap
    u[r,a] = -np.inf
    return u.max(1)


def match(z,sort,a,target):
    c = thresholds(z,sort,a)
    k = len(c)-np.count_nonzero(target!=a)
    if k==0 or k==len(c):
        return np.nextafter(c.min(),-np.inf) if k==0 else np.nextafter(c.max(),np.inf)
    b = np.partition(c,[k-1,k])
    return (b[k-1]+b[k])/2


def stats(y,a,q):
    good = (y==q)&(y!=a)
    other = (y!=q)&(y!=a)&(q!=a)
    return np.array([(q==y).mean(),good.sum()/(y!=a).sum(),good.sum()/(q!=a).sum(),
                     (q!=a).mean(),((q!=a)&(y==a)).mean(),good.mean(),other.mean()])


def path(i,age,tag):
    return SAVE/f'fit{tag}_{i}_{age}.npz'


def fitting(models,designs,tag=''):
    x,b,_,_ = designs
    base = Design(x,'Wide',0.)
    for i,age,w in models:
        start = process_time()
        p,log = base.fit(choices(w,x),46,2e-6,0)
        y = choices(w,b)
        z = scores(b,'Wide',0,p)
        print('fit',tag,i,age,'P',digest(*w),digest(p),*log,'cpu',process_time()-start)
        np.savez(path(i,age,tag),P=p,z=z,y=y)
    del base
    for key in METHODS:
        f = features(b,key)
        for i,age,_ in models:
            start = process_time()
            dest = path(i,age,tag)
            with np.load(dest) as fc:
                p = dict(fc)
            p[key],log = fit(p['z'],f,p['y'])
            print('fit',tag,i,age,key,digest(p[key]),*log,'cpu',process_time()-start)
            if key=='C':
                del p['z'],p['y']
            np.savez(dest,**p)


def predict(designs,coeff,donor,w,i,age):
    _,_,cal,test = designs
    a = answer(cal)
    t = answer(test)
    zc,zt = (scores(v,'Wide',0,coeff['P']) for v in (cal,test))
    pc,pt = (pin(v) for v in (cal,test))
    sc = {k:zc+features(cal,k)@coeff[k] for k in METHODS}
    st = {k:zt+features(test,k)@coeff[k] for k in METHODS}
    st['donor'] = zt+features(test,'T')@donor
    target = sc['T'].argmax(1)
    sc['P'],st['P'] = zc,zt
    for k in ('P','W','C'):
        lam = match(sc[k],pc,a,target)
        st[k+'m'] = st[k]+lam*pt
        print('match',i,age,k,lam,np.mean(target!=a),
              np.mean((sc[k]+lam*pc).argmax(1)!=a))

    ycal = choices(w,cal)
    f = ycal==a
    lam = match(zc[f],pc[f],a[f],target[f])
    st['Pf'] = zt+lam*pt
    print('false-match',i,age,lam,f.sum(),np.mean(target[f]!=a[f]))
    q = {k:v.argmax(1) for k,v in st.items()}
    y = choices(w,test)
    print('truth',i,age,len(y),np.sum(y!=t),digest(y))
    res = {'accuracy':np.mean(y==t)}
    for k,r in q.items():
        vals = stats(y,t,r)
        stamp(f'choice {i} {age} {k} {digest(r)}',vals)
        res.update({k+name:v for name,v in zip(LABELS,vals)})
    for k in ('P','Pm','W','C','Wm','Cm','donor','Pf'):
        p,r = q[k],q['T']
        w2 = (p!=t)&(r!=t)&(y!=t)
        won,lost = (p!=y)&(r==y),(p==y)&(r!=y)
        print('changes',i,age,k,'to T',np.sum(p!=r),'wins losses right wrong wrong2',
              *(np.sum(u&v) for u in (y==t,y!=t,w2) for v in (won,lost)))
        res[k+'ww'] = (np.sum(w2&won)-np.sum(w2&lost))/len(t)
    return res


def summarize(records):
    stats0 = Results(len(records)//2)
    for age in (1024,4096):
        rows = [s for (_,k),s in records.items() if k==age]
        def get(key):
            return np.array([r[key] for r in rows])
        def report(key,v,bound=None):
            if 'donor' in key and len(v)>1:
                Results(len(v)//2).report(f'H1.{age}.{key}',v.reshape(-1,2).mean(1),bound)
            else:
                stats0.report(f'H1.{age}.{key}',v,bound)
        for key in rows[0]:
            report(key,get(key))
        for k in ('P','Pm','W','C','Pf','Wm','Cm','donor'):
            for m in LABELS:
                bound = None
                if age==4096 and k=='P' and m=='A':
                    bound=.002
                if age==4096 and k=='Pm' and m=='R':
                    bound=.003
                report('T-'+k+'.'+m,get('T'+m)-get(k+m),bound)
        d = get('TA')-get('PA')
        if age==1024:
            early=d
        else:
            report('ageChange',d-early,.001)


def run(dev=False):
    spec = [(1937700+i,n) for i,(_,n) in enumerate(PANEL)] if dev else PANEL
    designs = [normal(s,n) for s,n in spec]
    print('base',BASE,'designs',spec,'means',MU,CLIP,'metrics',*LABELS)
    models = []
    for i in range(1 if dev else FIT):
        for age in (1024,4096):
            if dev:
                from az.zoo import checkpoint
                w = checkpoint(0,age*1024)
            else:
                w = weights(i,f'N{age}')
            models.append((i,age,w))
    fitting(models,designs)
    table = {}
    for i,k,w in models:
        with np.load(path(i,k,'')) as a, np.load(path(0 if dev else i^1,k,'')) as d:
            table[i,k] = predict(designs,a,d['T'],w,i,k)
    summarize(table)


if __name__=='__main__':
    run('dev' in sys.argv)
