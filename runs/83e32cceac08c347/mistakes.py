"""Supplementary prospective 288-start challenge. Rank information allowed at inference."""
from scipy.optimize import minimize

from primary import *

ASSIGN = ('power','binary','harmonic','M8','Q','O','other','skill','margin','final')
SCOPE = ('old','oldLow','oldHigh','oldMax','oldThird')
RIVAL = ('gap','maximum','logit','rank','geometry','margin','both')
FEATURES = ('rank','geometry','margin','both')
INDEX = np.full((10,10),28,int)
INDEX[SITES[:,0],SITES[:,1]] = np.arange(28)
INDEX[SITES[:,1],SITES[:,0]] = np.arange(28)
CAND = np.stack([np.delete(np.arange(10),j) for j in range(10)])
START = 96


def inputs(x):
    k = x.argsort(1)[:,::-1]
    y = k[:,1]
    other = CAND[y]
    v = x/np.maximum(x.std(1,keepdims=True),1e-12)
    return dict(y=y,other=other,x=x,v=v,ranks=k.argsort(1),high=k[:,0]>=8)


def logits(w,x):
    a,r,o = weights(w.astype(float))
    h = prefix(x,a,r)
    return suffix(h,x,a,r,o)[2]


def context(dev,n):
    f = freeze(True,n)['winner'] if dev else np.load(WORK/'frozen.npz')['winner']
    g = concat(dev,n,'geometry',['gram'])['gram']
    g = np.pad(g[:,:,:3],((0,0),(0,0),(0,0),(0,1)))
    now = concat(dev,n,'scoreA1',['task'])['task'][:,:,-1,0]
    code = concat(dev,n,'scorecut',['code'])['code']
    b = np.concatenate([q[:,:4] for q in (code[:,0],code[:,0],code[:,1],code[:,0],code[:,0])],1)
    return f[:,:,2]@PHASES,g,now,b


def columns(p,ids,z,sim,gram):
    y,j = p['y'][ids],p['other'][ids]
    i = ids[:,None]
    r = p['ranks'][i,j]
    m = r==0
    d = abs(p['v'][i,j]-p['v'][ids,y,None])
    late = j>=8
    f = [m,r==2,r==3,r==4,r==5,np.maximum(0,r-5),d,d*m,np.log(.02+d),np.log(.02+d)*m,
         (y>=8)[:,None]*m,late*m,(j==9)*m,(y==9)[:,None]*m,late*d,abs(j-y[:,None])]
    f.extend([j==s for s in range(1,10)])
    full = np.stack(f,2).astype(float)
    mat = gram[:,INDEX[j,y[:,None]]].transpose(1,2,0)
    lag = sim[abs(j-y[:,None])]
    geo = np.concatenate((lag[...,None],mat,mat*m[...,None]),2)
    rel = z[i,j]-z[ids,y,None]
    normalized = rel/np.maximum(z[ids].std(1,keepdims=True),1e-9)
    margin = np.stack([rel,normalized,rel*m,normalized*m,rel>0,rel==rel.max(1,keepdims=True)],2)
    return [full,geo,margin]


def features(cols,which):
    q,g,z = cols
    if which=='rank':
        return q
    if which=='geometry':
        return np.concatenate((q,g),2)
    if which=='margin':
        return np.concatenate((q,z),2)
    assert which=='both'
    return np.concatenate((q,g,z),2)


def probability(a):
    h = np.exp(a-a.max(1,keepdims=True))
    return h/h.sum(1,keepdims=True)


def estimate(f,y):
    mu = f.mean((0,1))
    sd = safe(f.std((0,1)))
    rows = np.arange(len(y))
    x = np.ascontiguousarray((f.reshape(-1,f.shape[-1])-mu)/sd)
    def objective(w):
        z = (x@w).reshape(len(y),9)
        p = probability(z)
        ce = -np.log(p[rows,y]).mean()
        p[rows,y] -= 1
        return ce+.00025*(w@w),p.ravel()@x/len(y)+.0005*w
    result = minimize(objective,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                      options={'maxiter':180,'ftol':1e-10,'gtol':2e-6})
    print('fit',len(y),len(sd),'steps',result.nit,'objective',result.fun,'converged',result.success)
    assert np.isfinite(result.fun)
    return result.x/sd


def fit_dev(n):
    rng = np.random.default_rng(1899820)
    p = inputs(evaluation(True)[0])
    f,g,_,_ = context(True,n)
    pred = concat(True,n,'scoreA2',['win'])['win']
    samples,ys = [],[]
    for at in range(0,n,8):
        mid = arrays(True,at,'A1')['w'][:,:,-1]
        for row in range(8):
            for k,w in enumerate(mid[row]):
                i = at+row
                z = pred[i,k]
                err = np.flatnonzero(z!=p['y'])
                take = rng.choice(err,min(16,len(err)),replace=False)
                if not len(take):
                    continue
                q = {key:value[take] for key,value in p.items()}
                current = logits(w,q['x'])
                samples.append(columns(q,np.arange(len(take)),current,f[i,k],g[i,k]))
                ys.append((q['other']==z[take,None]).argmax(1))
    cols = [np.concatenate(v) for v in zip(*samples)]
    y = np.concatenate(ys)
    params = {k:estimate(features(cols,k),y) for k in FEATURES}
    name = (WORK if n!=64 else HERE)/'mistakes.npz'
    np.savez(name,**params)
    print('model',sha(params))


def predict_error(p,z,c,f,g,parameters):
    ix = np.flatnonzero(c!=p['y'])
    slots = p['other'][ix]
    cols = columns(p,ix,z,f,g)
    truth = (slots==c[ix,None]).argmax(1)
    j = np.arange(len(ix))
    rank = p['ranks'][ix,c[ix]]
    prior = np.argmin(p['ranks'][ix[:,None],slots],axis=1)
    gap = np.argmin(cols[0][:,:,6],axis=1)
    now = z[ix[:,None],slots].argmax(1)
    hits = [(v==truth).sum() for v in (gap,prior,now)]
    loss = []
    for key in FEATURES:
        scores = features(cols,key)@parameters[key]
        hits.append((scores.argmax(1)==truth).sum())
        loss.append(-np.log(probability(scores)[j,truth]).sum())
    return np.array([len(ix),(rank==0).sum(),(rank==2).sum(),(rank>2).sum(),*hits,*loss])


def compare(p,u,v,pair):
    # Every event has two possible assignments of one correct and one observed wrong destination.
    y = p['y']
    i = np.flatnonzero(((u==y)^(v==y))&(y<8)&(u<8)&(v<8))
    wrong = u[i]!=y[i]
    alt = np.where(wrong,u[i],v[i])
    good = y[i]
    lag = abs(alt-good)
    rank = p['ranks'][i,alt]
    d = INDEX[good,alt]
    def score(row):
        sim,b,code,g,sham,acc,z,last = row
        return np.stack([sim[lag],b[good]*b[alt],np.round(PHASES[code,lag],12),*g[:,d],sham[lag],
                         np.full(len(i),-acc),(z[i,alt]-z[i,good])/np.maximum(z[i].std(1),1e-9),last[lag]],1)
    mark = score(pair[0])-score(pair[1])
    right = .5+.5*np.sign(mark)*np.where(wrong,1,-1)[:,None]
    # Index orientation is randomized by a within-lesson shift in the quartet.
    use = np.stack([np.ones(len(i),bool),~p['high'][i],p['high'][i],rank==0,rank==2])
    return use.astype(float)@np.column_stack((np.ones(len(i)),right))


def block(dev,at,context0,n,params):
    p = inputs(evaluation(True)[0] if dev else np.random.default_rng(1896400).standard_normal((4096,10)))
    f,g,acc,b = context0
    mid = arrays(dev,at,'A1')['w'][:,:21,-1]
    last = arrays(dev,at,'A2')['w'][:,:21,-1]
    finalq = arrays(dev,at,'causal')['spec']@PHASES
    other = (np.arange(at,at+8)+1-(0 if dev else START))%(n if dev else n-START)+(0 if dev else START)
    observations,bins = [],[]
    for h in range(8):
        i = h+at
        z = [logits(w,p['x']) for w in mid[h]]
        future = [logits(w,p['x']).argmax(1) for w in last[h]]
        observations.append([predict_error(p,u,c,f[i,k],g[i,k],params) for k,(u,c) in enumerate(zip(z,future))])
        def one(k):
            return (f[i,k],b[i,k-1],0 if (k-1)%4<2 else 3,g[i,k],f[other[h],k],acc[i,k],z[k],finalq[h,k])
        groups = []
        for a in REPEAT[1:]:
            v = [np.zeros((len(SCOPE),len(ASSIGN)+1)) for _ in range(2)]
            for k,l in combinations(ix(a),2):
                same = int((k-1)//2==(l-1)//2)
                v[same] += compare(p,future[k],future[l],(one(k),one(l)))
            groups.append(v)
        bins.append(groups)
    return np.array(observations),np.array(bins)


def run_blocks(dev,start,stop):
    n = DEVN if dev else N
    ctx = context(dev,n)
    with np.load(HERE/'mistakes.npz') as data:
        params = dict(data)
    st = process_time()
    for at in range(start,stop,8):
        raw,assign = block(dev,at,ctx,n,params)
        write(path(dev,at,'extra'),raw=raw,assign=assign)
        print('through',at+8,'CPU',process_time()-st)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='fit':
        fit_dev(int(sys.argv[2]))
    else:
        assert cmd in ('dev','held')
        run_blocks(cmd=='dev',int(sys.argv[2]),int(sys.argv[3]))
