"""No frequency enters the edit. The signed destination spectrum is measured after it."""
from features import *


def prefix(x,a,r):
    h = np.maximum(x[:,:1]*a,0.)
    for t in range(1,8):
        h = np.maximum(h@r.T+x[:,t:t+1]*a,0.)
    return h


def suffix(h,x,a,r,o):
    h9 = np.maximum(h@r.T+x[:,8:9]*a,0.)
    h10 = np.maximum(h9@r.T+x[:,9:10]*a,0.)
    return h9,h10,h10@o.T


def paired(z,d):
    return np.stack(((z+d).argmax(1),(z-d).argmax(1)))


def perturbed(h,x,a,r,o,dh,clip=False):
    choices = []
    for u in (h+dh,h-dh):
        if clip:
            np.maximum(u,0.,out=u)
        choices.append(suffix(u,x,a,r,o)[-1].argmax(1))
    return np.stack(choices)


def susceptibility(c,eta):
    return (I[c[0]]-I[c[1]]).T@eta/len(eta)


def gates(o,r,sd,g,h):
    joint = h.T.astype(float)@g/len(g)
    exact = o@(r*joint)@r*sd
    avg = (o*h.mean(0))@r*g.mean(0)@r*sd
    return exact,avg


def linear(dh,r,o,g,q):
    return (((dh@r.T)*g)@r.T*q)@o.T


def rank2(a):
    x = np.linalg.svd(a,full_matrices=False)[0][:,:2]
    return x@x.T


def fproj(k):
    x = np.exp(2j*np.pi*((k*np.arange(10))%10)/10)
    return np.outer(x,x.conj()).real/(10 if k==5 else 5)


def fscore(c,truth,guess):
    change = truth!=c
    new = guess!=c
    correct = guess==truth
    n = (change&correct).mean()
    return n/max(change.mean(),1e-12),n/max(new.mean(),1e-12),2*n/max(change.mean()+new.mean(),1e-12)


def development(v,x,eta,xc,eps):
    a,r,o = weights(v.astype(float))
    o = center(o)
    h = prefix(x,a,r)
    m,z,p = suffix(h,x,a,r,o)
    win = p.argmax(1)
    hc = prefix(xc,a,r)
    mc,zc,pc = suffix(hc,xc,a,r,o)
    sd,_ = scales(hc)
    sd10,_ = scales(zc)
    L,B = gates(o,r,sd,mc>0,zc>0)
    K = o*sd10
    U = center(xc).T@zc/safe(sd10)
    M = center(I[xc.argmax(1)]).T@zc/safe(sd10)
    dh = eps*(eta*sd)
    g = linear(dh,r,o,m>0,z>0)
    true = perturbed(h,x,a,r,o,dh)
    clipped = perturbed(h,x,a,r,o,dh,True)
    Q = susceptibility(true,eta)
    d = (true!=win).mean()
    gap = (true[0]!=true[1]).mean()
    ans = [d,gap,(clipped!=win).mean(),(true!=x.argsort(1)[:,-2]).mean(),theta(center(Q[:8]))]
    s = spectrum(Q)
    signals = dict(L=L,ind=B,O=K,M=M,S=U)
    for q in signals.values():
        ans += [((s-spectrum(q))**2).sum(),(Q*q).sum()/max(1e-20,np.linalg.norm(Q)*np.linalg.norm(q))]
    projections = [fproj(spectrum(v).argmax()+1) for v in (U,K,L)]
    choices = [g,g@rank2(K),g@rank2(L),*[g@k for k in projections],
               eps*eta@L.T,eps*eta@B.T,eps*eta@K.T]
    norm = np.linalg.norm(g)
    for j,u in enumerate(choices):
        if j>=1:
            u = u*norm/max(np.linalg.norm(u),1e-20)
        ans += list(fscore(win,true,paired(p,u)))
    return np.r_[s,ans]


def explore(n):
    w = np.concatenate([arrays(True,i,'A2')['w'][:,:5,-1] for i in range(0,n,8)])
    rng = np.random.default_rng(1899961)
    x = rng.normal(size=(8192,10))
    xc = rng.normal(size=(4096,10))
    eta = rng.normal(size=(len(x),16))
    for e in (.025,.05,.10,.20):
        st = process_time()
        v = np.array([[development(v,x,eta,xc,e) for v in row] for row in w])
        z = v.mean((0,1))
        print('sigma',e,'CPU s',process_time()-st,'mean spectrum',z[:5].round(3))
        print('  change, gap, clipped change, error, angle',z[5:10].round(4))
        print('  L,ind,O,M,S squared errors, cosine\n',z[10:20].reshape(-1,2).round(4))
        print('  J,rank2 O,L, peak S,O,L, avg,ind,O recall/precision/F1\n',z[20:].reshape(-1,3).round(4))
        print('  effect k1 vs k4',((v[:,1:3]-v[:,3:5]).mean((0,1)))[:10].round(4))


if __name__=='__main__':
    explore(int(sys.argv[1]))
