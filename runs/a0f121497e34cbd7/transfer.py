"""Reachable prefix shifts versus hidden-state edits. Polar rank control from 1663b34."""
from assay import *

K = 7
angle = np.arange(K)[:,None]*np.arange(1,4)*2*np.pi/K
F = np.stack([np.cos(angle),np.sin(angle)],2).reshape(K,6)*np.sqrt(2/K)


def polar(x):
    u,s,v = np.linalg.svd(x,full_matrices=False)
    return u@v, s[-1]/s[0]


def geometry(w,x):
    h = forward(w,x[:,:K])
    mu = h.mean(0)
    std = h.std(0)
    std = np.where(std>0,std,np.maximum(abs(w.Wi),1e-15))
    z = (h-mu)/std
    e,u = np.linalg.eigh(z.T@z/len(z))
    sd = np.sqrt(e.clip(0)+1e-6)
    read = ((u/sd)@u.T)/std[:,None]
    write = ((u*sd)@u.T)*std
    q = (h-mu)@read
    i,j = (-x[:,:K]).argsort(1).T[:2]
    A,B = q.T@F[i],q.T@F[j]
    rank,smin = polar(np.hstack((A/np.linalg.norm(A),B/np.linalg.norm(B))))
    raw,_ = polar(q.T@x[:,:K]@F)
    return mu,read,write,rank,raw,smin


def norm(x):
    return np.sqrt(np.einsum('ij,ij->i',x,x))[:,None]


def shifts(w,p,cal,seed,trace=False):
    x = p.x
    z = x[:,:K]
    h = forward(w,z)
    mu,white,undo,rank,raw,smin = geometry(w,cal)
    q = (h-mu)@white
    rng = np.random.default_rng(seed)
    def read(v):
        return (forward(w,x[:,K:],v)@w.Wo.T).argmax(1)
    base = read(h)
    i,j = np.argsort(-z,axis=1).T[:2]
    H,L = i==p.y,j==p.y
    short = {m:onlytwo(z,m) for m in (1,2,3)}
    old = {m:forward(w,v) for m,v in short.items()}
    out,paths = {},{}
    for sign in [-1,1]:
        perm = (np.arange(K)+sign)%K
        target = read(forward(w,np.roll(z,sign,axis=1)))
        copy = np.where(base<K,(base+sign)%K,base)
        truth = np.where(p.y<K,(p.y+sign)%K,p.y)
        rot = F[perm].T@F-np.eye(6)
        def delta(u):
            return (q@u@rot.T@u.T)
        dm,ds = delta(rank[:,:6]),delta(rank[:,6:])
        phase = dm+ds
        vectors = dict(phase=phase,lead=dm,second=ds,input=delta(raw))
        for m,v in short.items():
            vectors['top'+str(m)] = (forward(w,np.roll(v,sign,axis=1))-old[m])@white
        for k in ('phase','top2'):
            sham = rng.normal(size=q.shape)
            vectors[k+'Sham'] = sham*(norm(vectors[k])/norm(sham))
        d = vectors['top2']
        vectors['reverse'] = -d
        vectors['matched'] = d*norm(phase)/np.maximum(norm(d),1e-50)
        guesses = dict(copy=copy,unchanged=base)
        for name,v in vectors.items():
            state = h+v@undo
            guesses[name] = read(state)
            out['off/'+name] = out.get('off/'+name,0)+np.r_[np.sum((state< -1e-9).any(1)),len(h),np.sum(norm(v)**2)]
            if name=='top2':
                guesses['clipped'] = read(state.clip(0))
        for name,g in guesses.items():
            hit = (target!=base)&(target==g)
            out[name] = out.get(name,0)+np.r_[choices(base,target,g,p.y,truth),
                    (hit&H).sum(),(H&(target!=base)).sum(),(hit&L).sum(),(L&(target!=base)).sum()]
        if trace:
            paths[sign] = dict(guesses,target=target,truth=truth,base=base)
    out['smin'] = smin
    if trace:
        return out,paths
    return out


def timing(w,x,c):
    """Both orders of the top two at the specified positions, other slots in original order."""
    a,r,o = w
    i = np.arange(len(x))
    idx = x.argsort(1)
    hi,lo = x[i,idx[:,-1]],x[i,idx[:,-2]]
    rest = x[x<lo[:,None]].reshape(len(x),8)
    out = []
    for first,last in [(8,9),(4,9),(7,8)]:
        local = []
        for left,right in ((hi,lo),(lo,hi)):
            y = last if left is hi else first
            v = np.zeros_like(x)
            v[:,first],v[:,last] = left,right
            v[:,np.delete(np.arange(10),[first,last])] = rest
            before = forward(w,v[:,:last])
            after = forward(w,v[:,last:],before)
            z = after@o.T
            answer = z.argmax(1)
            t = before@(-r[c]/a[c])
            local.append([np.mean(answer==y),np.mean((a[c]*(right-t))>0),
                          np.mean((z[:,last]-z[:,first])*(1 if y==last else -1)),
                          np.mean(abs(ndtr(t)-ndtr(v[:,:last].max(1).clip(0))))])
        out.append(local)
    return np.array(out)


def restore(native,arm,p,ids):
    """Compare cross-learner drive transfer to distribution and exact paired-message controls."""
    w = arm['w']
    a,r,o = w
    c,j,k,other = ids
    y = native['base']
    pred = arm['base']
    src,t = native['tau'],arm['tau']
    v = p.x.T
    target = (a[c]*(v-src)).clip(0)
    curr = (a[c]*(v-t)).clip(0)
    # Oracle marginal control, same multiset of drives at each call, ordered by recipient drive.
    rank = lambda x: np.argsort(np.argsort(x,axis=1,kind='stable'),axis=1,kind='stable')
    transplanted = np.take_along_axis(np.sort(a[c]*(v-src),axis=1),rank(a[c]*(v-t)),axis=1)
    level = v-transplanted/a[c]
    paired = t+native['message']-arm['message']
    out = {}
    for name,f in [('native',src),('marginal',level),('edge',paired),('remainder',t+src-paired)]:
        guess = impulse.replace(w,p.x,[c],f[...,None]).argmax(1)
        gate = a[c]*(v-f)>0
        out[name] = np.r_[choices(pred,y,guess,p.y),gate.sum(),np.sum(gate!=(target>0)),
                           (target>0).sum(),(curr>0).sum(),np.sum((curr>0)!=(target>0)),
                           np.sum((guess==y)&(y!=p.y)),np.sum(y!=p.y)]
    assert out['marginal'][15]==out['native'][15]
    return out
