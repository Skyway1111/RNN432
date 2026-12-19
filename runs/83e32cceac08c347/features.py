"""FP64 lag diagnostics. All Fourier columns except DC used, including real Nyquist once."""
from time import process_time
import sys
from design import *


def center(x):
    return x-x.mean(0)


def unit(x):
    n = np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,n,out=np.zeros_like(x),where=n>0)


def theta(a):
    x,y = a[:-1],a[1:]
    z = (x*y).sum()/(np.linalg.norm(x)*np.linalg.norm(y)+1e-40)
    return np.rad2deg(np.arccos(np.clip(z,-1,1)))


def spectrum(a):
    x = np.fft.rfft(a,axis=0)[1:]
    v = np.einsum('ij,ij->i',x.real,x.real)+np.einsum('ij,ij->i',x.imag,x.imag)
    v[-1] *= .5
    return v/max(1e-40,v.sum())


def weights(w):
    return w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16)


def eigen(r):
    v = np.linalg.eigvals(r)
    k = abs(np.angle(v))*5/np.pi
    mask = k>=.5
    mag = np.abs(v)
    i = np.argmax(mag*mask)
    c = np.argmax(mag*(v.imag>0))
    bins = np.zeros(6)
    np.maximum.at(bins,np.rint(k).astype(int),mag)
    return np.r_[bins[1:],36*k[i]*mask[i],36*k[c]*(v[c].imag>0)]


def safe(sd):
    return np.where(sd>0,sd,1.)


def scales(h):
    mu = h.mean(0)
    cov = h.T@h/len(h)-np.outer(mu,mu)
    sd = np.sqrt(np.maximum(0.,np.diag(cov)))
    t = safe(sd)
    return sd,cov/(t[:,None]*t[None])


def forward(x,a,r):
    p = x[:,:1]*a
    h = np.maximum(p,0.)
    gates = []
    for t in range(1,10):
        p = h@r.T
        p += x[:,t:t+1]*a
        if t>=6:
            gates.append((p>0).mean(0))
        h = np.maximum(p,0.,out=p)
    return h,np.mean(gates,0)


def prepare(x):
    order = x.argsort(1)
    y,m = order[:,-2],order[:,-1]
    probes = center(np.concatenate([x,I[y],I[m]],1)).T.copy()/len(x)
    return x,probes,y,m


def metric(w,panel):
    a,r,o = weights(w.astype(float,copy=False))
    x,c,y,m = panel
    h,p = forward(x,a,r)
    sd,V = scales(h)
    u,b,l = np.split((c@h)/safe(sd),3)
    z = h@o.T
    o = center(o)*sd
    inv = np.linalg.solve(V+.01*np.eye(16),u.T).T
    win = z.argmax(1)
    good = win==y
    acc = good.mean()
    old = y<8
    hi = old&(m>=8)
    d = np.r_[acc,good[hi].mean(),good[old&~hi].mean(),(win==m).mean(),
              (z==z.max(1,keepdims=True)).sum()/len(z)-1,((p>0)&(p<1)).sum()]
    # Lag profiles, leading phases and nearest-neighbor angular step of the older slots.
    lag = (u,b,l,o,inv)
    gram = [center(v[:8]) for v in lag]
    ang = [theta(v) for v in gram]
    power = [np.linalg.norm(q) for q in lag]
    raw,gate = eigen(r),eigen(p[:,None]*r)
    return np.stack([spectrum(v) for v in lag]),np.array(ang),np.array(power),raw,gate,d,win.astype('i1')


def batch(w,panel,answers=False):
    items = []
    for v in w.reshape(-1,432):
        out = metric(v,panel)
        items.append(out if answers else out[:-1])
    return {k:np.stack(v).reshape(*w.shape[:-1],*v[0].shape)
            for k,v in zip(('spec','ang','power','raw','gate','task','answer'),zip(*items))}


def panel(seed,n=4096):
    return prepare(np.random.default_rng(seed).standard_normal((n,10)))


def brief(res,keys):
    s = res['spec']
    for a in ''.join(dict.fromkeys(k[0] for k in keys)):
        i = [j for j,k in enumerate(keys) if k[0]==a]
        sp = s[:,i]
        print(a,'S',sp[:,:,0].mean((0,1)).round(3),'O',sp[:,:,3].mean((0,1)).round(3),
              'ang',res['ang'][:,i].mean((0,1)).round(1),'task',res['task'][:,i,:4].mean((0,1)).round(3))
        if len(i)>1:
            h = len(i)//2
            on = sp[:,:h]-sp[:,h:]
            print(' J(S,y,M,O,ls)',(.5*(on[...,0]-on[...,3])).mean((0,1)).round(4),
                  'dtheta',(res['ang'][:,i[h:]]-res['ang'][:,i[:h]]).mean((0,1)).round(1))


def test(dev,n):
    p = panel(1899960)
    load = lambda name,field: np.concatenate([arrays(dev,at,name)[field] for at in range(0,n,8)])
    keys = arrays(dev,0,'A2')['keys']
    for name,k,t in [('cut',1,1024),('A1',2,2048),('A1',4,8192),('A2',0,16384),('A2',2,65536)]:
        w = load(name,'s' if name=='cut' else 'w')[:,:,0 if name=='cut' else k]
        st = process_time()
        res = batch(w,p)
        print('age',t,'seconds',process_time()-st)
        brief(res,keys[:w.shape[1]])


if __name__=='__main__':
    test(True,int(sys.argv[1]))
