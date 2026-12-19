from position_guess import *
from scipy.special import logsumexp

def panelset(seed):
    # Two independent iid panels. Aggregate first and second moments over both.
    return np.concatenate([np.random.default_rng(s).standard_normal((4096,10)) for s in (seed,seed+1)])
def read(group):
    b,a,r=(np.stack([np.load(folder/f'weights_{s}.npz')[k] for s in group]) for k in ('b','a','r'))
    v={k:np.concatenate([np.load(folder/f'predict_{s}.npz')[k] for s in group[::4]])[:len(group)] for k in ['init',*modes]}
    return b,a,r,v
def spectral(M):
    eig=np.linalg.eigvals(M)
    f=np.abs(np.angle(eig))*5/np.pi
    return np.array([abs(eig[abs(f-k)<.5]).max(initial=0) for k in range(6)])
def shape(A,sd):
    A=A/np.where(sd>1e-15,sd,1)
    W=power(A).sum(1)
    return W/max(1e-20,W.sum()),W.sum()/16
def inferred(w,fixed=False):
    v=propagate(w,'first',True)
    p=np.stack([q[2] for q in v])
    c=deterministic(w,p[:,None] if not fixed else np.full((10,1,16),.5))
    sd=np.sqrt(np.maximum(np.diag(v[-1][1]),0))
    return (*shape(c,sd),spectral(p[-4:].mean(0)[:,None]*w.Wh)[1:])
def scored(p,x,y,b,check=False):
    w=field.unpack(p,16,10)
    a,R,o=w
    m,H=masks(w,x)
    rate=m[-4:].mean((0,1))
    c=H-H.mean(0)
    sd=np.sqrt((c*c).mean(0))
    X=x.T@c/len(x)
    sig,energy=shape(X,sd)
    if check:
        s,g,h=gauge_signal(p,x)
        np.testing.assert_allclose(s,sig,atol=1e-12)
        np.testing.assert_allclose(g[1:],spectral(rate[:,None]*R)[1:])
        np.testing.assert_allclose(h[1:],spectral(R)[1:])
    native=(np.eye(10)[y].T@c)/len(y)
    nat,en=shape(native,sd)
    A=X/np.where(sd>1e-15,sd,1)
    lag=(b@A)**2
    strength=lag.sum(1)/(10*16)
    z=H@o.T
    store=z@b.T
    labels=b[:,y].T
    win=z.argmax(1)
    acc=(win==y)
    unique=(z==z.max(1,keepdims=True)).sum(1)==1
    winlabels=b[:,win].T
    pred=(winlabels==labels)
    margin=np.mean(store*labels,axis=0)
    rms=np.sqrt(np.mean(store**2,axis=0))
    return dict(freq=sig,energy=energy,gated=spectral(rate[:,None]*R)[1:],raw=spectral(R)[1:],
                gate0=spectral(rate[:,None]*R)[0],response=nat,reffect=en,
                strength=strength,acc=acc.mean(),strict=(unique&acc).mean(),tie=(~unique).mean(),
                group=pred.mean(0),binary=(.5+.5*np.sign(store)*labels).mean(0),margin=margin,
                wrong=(pred&(~acc)[:,None]).mean(0),
                align=margin/np.where(rms>0,rms,1),loss=(logsumexp(z,axis=1)-z[np.arange(len(x)),y]).mean(),
                win=win.astype(np.int8))
def table(arr,fn):
    names,rows=[],[]
    for w in arr.reshape(-1,432):
        q=fn(w)
        if not names:names=list(q.keys())
        rows.append(tuple(q[k] for k in names))
    return {k:np.stack(v).reshape(arr.shape[:-1]+np.shape(v[0])) for k,v in zip(names,zip(*rows))}
def scan_one(args):
    s,seed,small=args
    z=np.load(folder/f'weights_{s}.npz')
    b,a,r=z['b'],z['a'],z['r']
    mid=ages.index(1024)
    if small:a,r=a[:,mid:mid+1],r[:,[2,3,5]]
    x=panelset(seed)
    y=x.argsort(1)[:,-2]
    result={}
    def evaluate(p):return scored(p,x,y,b)
    def cross(p):
        w=field.unpack(p,16,10)
        mask,h=masks(w,x)
        c=h-h.mean(0)
        X=x.T@c/len(x)
        freq,en=shape(X,c.std(0))
        return {'freq':freq,'energy':en,'gated':spectral(mask[-4:].mean((0,1))[:,None]*w.Wh)[1:]}
    for k,t in [('train',a),('again',r),('cross',shuffle(z['a'][:,mid]))]:
        for key,value in table(t,cross if k=='cross' else evaluate).items():result[k+'_'+key]=value
    return result
def collect(group,seed,dest,small=False):
    tic=process_time()
    with ThreadPoolExecutor(2) as pool:
        vals=[]
        for s,v in zip(group,pool.map(scan_one,[(s,seed,small) for s in group])):
            vals.append(v)
            print('scan',s,process_time()-tic,flush=True)
    store={k:np.stack([v[k] for v in vals]) for k in vals[0]}
    output(folder/dest,**store)
    print('digest',sha256((folder/dest).read_bytes()).hexdigest())
def check():
    b,a,r,v=read(range(5,6))
    p=a[0,4,4]
    x=panelset(866641)
    y=x.argsort(1)[:,-2]
    q=scored(p,x,y,b[0],True)
    perm=np.random.default_rng(12).permutation(16)
    u=np.exp(np.random.default_rng(16).normal(size=16))
    wi,rr,o=field.unpack(p,16,10)
    pp=field.pack((wi[perm]*u,rr[perm][:,perm]*u[:,None]/u[None,:],o[:,perm]/u))
    z=scored(pp,x,y,b[0])
    for k in q:np.testing.assert_allclose(q[k],z[k],atol=1e-10)
    print('invariance passed',q['freq'],q['binary'])
if __name__=='__main__':
    if sys.argv[1]=='test':check()
    elif sys.argv[1]=='dev':collect(dev,866641,'dev-eval.npz')
    elif sys.argv[1]=='held':collect(held,866700,'held-eval.npz')
