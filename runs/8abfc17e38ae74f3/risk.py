"""Three calibrated outcomes per edge. All coefficients fit to the development trajectories."""
import hashlib
import numpy as np
from train import WORK, STEP, load, R, END, ROOT
from collect import DEV, HELD, CUT

def peers(x):
    total=x.reshape(-1,16,16).sum(1,keepdims=True)
    return (total-x.reshape(-1,16,16)).clip(0,2).reshape(-1,256)

def terms(f):
    r,d,L,v=(f[k] for k in ('r','drift','neg','v'))
    top=f['top']*(1.-f['diag'])
    # Shared prior for the detector, receiver gain and recent normalized Adam pressure.
    receiver=(.65-.35*f['b']).clip(.1,1.)
    velocity=(.25+1.5*d).clip(.05,1.)
    core=top*(f['a']/7).clip(0,1.5)*receiver*np.sqrt(L.clip(0,2))*velocity
    base=[r,L,d,top,core]
    def score(weight):
        s=core*weight
        return base+[s,s*(.25+peers(s))]
    tiny=f['small']
    net=tiny+.5*f['sg']
    return {
        'size':[r,L,np.maximum(0,L-1)],
        'lag':[r,L,d,f['m'],np.log(v+1.e-8),f['mv']],
        'gradient':[r,L,d,f['grad'],f['gradv'].clip(-3,3),f['mv'],np.log(v+1.e-8),top,core],
        'power':[r,L,d,np.log1p(f['power']),f['live'],f['leak'],top,core],
        'scalar':base,
        'rate':score((1-f['q']).clip(0,1)*f['oi']),
        'rate_all':score((1-f['q']).clip(0,1)*f['oi'])+[f['occ'],f['oi'],f['oj'],f['q']],
        'amplitude':score((1-f['leak']).clip(0,1)),
        'unsigned':score(tiny),
        'local':base+[core*net],
        'pressure':score(net),
        'adapt':score(net*f['dv'].clip(.35,1.65)),
    }

def ridge(x,y,lam):
    mean=x.mean(0)
    sd=x.std(0)+1.e-10
    X=(x-mean)/sd
    fit=np.linalg.solve(X.T@X/len(x)+lam*np.eye(X.shape[1]),X.T@y/len(x))/sd[:,None]
    return fit,y.mean(0)-mean@fit

def regress(x,y,ok,lam,features,held,base):
    X=np.stack(features,-1)
    labels=np.stack((x-y,(-y-3).clip(0),y<-3),-1)
    beta,alpha=ridge(X[ok],labels[ok],lam)
    est=alpha+np.stack(held,-1)@beta
    return np.stack((base-est[...,0],est[...,1].clip(0),est[...,2].clip(0,1)),-1)

def forecast(t,diagnose=False):
    dev=dict(np.load(WORK/f'dev{t}features.npz'))
    y=np.stack([load(i)[:,0,R] for i in DEV]).astype(float)
    ok=y[:,:1+t//STEP].min(1)>=-3
    X=terms(dev)
    # One penalty across methods except for the simple few-variable baselines.
    penalty=dict(size=.05,lag=.05,gradient=.05,power=.05,scalar=.05)
    if diagnose:
        print('development only LOO',t,'at risk',ok.sum(),'positives',((y[:,-1]<-3)&ok).sum())
        for key,design in X.items():
            p=np.concatenate([regress(dev['r'],y[:,-1],ok&(np.arange(len(y))[:,None]!=i),
                                      penalty.get(key,1.),design,[q[i:i+1] for q in design],
                                      dev['r'][i:i+1]) for i in range(len(y))])
            l=np.stack([y[:,-1],(-y[:,-1]-3).clip(0),y[:,-1]<-3],-1)
            print(key,((p-l)[ok]**2).sum(0))
        return
    f=dict(np.load(WORK/f'held{t}features.npz'))
    Z=terms(f)
    return {key:regress(dev['r'],y[:,-1],ok,penalty.get(key,1.),xx,Z[key],f['r'])
            for key,xx in X.items()}

def select(p,r,ok):
    # Rank learners before continuations, each pair contains two still-at-risk negative edges.
    selected=[]
    for i in HELD:
        mask=ok[i]&(r[i]<0)
        assert mask.sum()>1
        k=int(np.argmax(np.where(mask,p[i],-np.inf)))
        mask[k]=False
        m=int(np.argmin(np.where(mask,abs(r[i]-r[i,k]),np.inf)))
        selected.append((i,k,m))
    return np.array(sorted(selected,key=lambda z:-p[z[0],z[1]])[:64])

def digest(items):
    h=hashlib.sha256()
    for key in sorted(items):
        x=items[key]
        h.update(key.encode())
        h.update(str(x.shape).encode())
        h.update(x.tobytes())
    return h.hexdigest()

def lock():
    first=np.stack([np.load(WORK/f'prefix{i:03d}.npz')['first'] for i in HELD])
    out=dict(first=first)
    for t in (0,8192,CUT):
        p=forecast(t)
        out.update({f't{t}_{key}':v for key,v in p.items()})
        f=dict(np.load(WORK/f'held{t}features.npz'))
        out[f'w{t}']=f['r']
        out[f'top{t}']=f['top']
        if t==CUT:
            out['selected']=select(-p['pressure'][...,0],f['r'],first==0)
    path=WORK/'lock.npz'
    np.savez(path,**out)
    print('sealed held forecast content',digest(out))
    print('selected',out['selected'].tolist())

if __name__=='__main__':
    import sys
    if 'dev' in sys.argv:
        for t in (8192,CUT):
            forecast(t,True)
    else:
        lock()
