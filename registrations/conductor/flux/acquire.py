from rules import *
from choose import choose
from experiments.gate_jumps import update
ages=(2048,4096,16384)
dst=abspath/'results';dst.mkdir(exist_ok=True)
trials=24
follow=np.array([0,1,2,6,7,12])
def key(i,j):return 10000+10*i+3*j+(i%10)
def digest(a):
    h=hashlib.sha256()
    for k in sorted(a):
        h.update(k.encode())
        h.update(np.asarray(a[k]).tobytes())
    return h.hexdigest()
def writeout(tag,i,j,d):
    f=fname(tag,i,j)
    tmp=f.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**d)
    tmp.replace(f)
def fname(tag,i,j):return dst/f'{tag}-{i}-{j}.npz'
def init(i,j,dev=False):
    if dev:return initial(865000+i,ages[j])
    f=np.load(R/'carrier'/'assign'/f'{881000+i}-weights.npz')
    assert f['steps'][-1]==16384 and f['arms'][0]=='N'
    return f['states'][list(f['steps']).index(ages[j]),0].astype(float)
def gradient(v,x,y):
    w=field.unpack(v,16,10)
    return jumps.gradient(w,x,*jumps.residuals(w,x,y))
def train(s,age,rng,steps):
    # full optimizer snapshots for each sign pattern and paired training copy
    rates0=response.rates(16,age,steps)
    z=s.copy()
    for j in range(1,steps):
        x=rng.standard_normal((1024,10))
        y=x.argsort(1,kind='stable')[:,-2]
        for b in z:
            b[:]=update(b,gradient(b[0],x,y),rates0[j],age+j+1)
        if j in (3,15,63):yield z[:,0].copy()
def table(pair,y):
    left,right=pair
    weights=[]
    for p,q in zip(left,right):
        a=p!=q
        z=(100*p+10*q+y)[a]
        weights.append(np.bincount(z,minlength=1000).reshape(10,10,10))
    correct=(pair==y).sum(-1)
    return np.stack(weights),correct
def advance(state,age,rng,S,check=False):
    eta=response.rates(16,age,1)[0];t=age+1
    x=rng.standard_normal((2,1024,10))
    y=x.argsort(2,kind='stable')[:,:,-2]
    grads=np.stack([gradient(state[0],z,g) for z,g in zip(x,y)])
    native=np.stack([update(state,g,eta,t) for g in grads])
    mix=np.where(S[None,:,None,:]>0,native[:,None],native[::-1,None])
    if check:
        np.testing.assert_array_equal(np.abs(mix[1]-mix[0]),np.broadcast_to(abs(native[0]-native[1]),mix.shape[1:]))
        alt=np.where(S[None]>0,grads[:,None],grads[::-1,None])
        for m,h in zip(mix,alt):
            for b,g in zip(m,h):np.testing.assert_array_equal(update(state,g,eta,t),b)
    return mix
def observe(state,age,u,S,n=trials,dev=False,steps=64):
    rng=np.random.default_rng([883650,u])
    x=np.random.default_rng([883651,u]).standard_normal((8192,10))
    y=x.argsort(1,kind='stable')[:,-2]
    rep=np.stack([advance(state,age,rng,S,p==0) for p in range(n)])
    labels=choose(rep[:,:,:,0,:],x)
    if dev:
        for v,Y in zip(rep[0,0],labels[0,0]):
            np.testing.assert_array_equal(classify(field.unpack(v[0],16,10),x),Y)
    key0=[table(pair,y) for pair in labels]
    grids=np.stack([a for a,b in key0])
    acc=np.stack([b for a,b in key0])
    short=rep[:2,:,follow,:,:].reshape(2,-1,3,432)
    release=[]
    for p,s in enumerate(short):
        future=np.random.default_rng([883653,u,p])
        paths=np.stack(list(train(s,age,future,steps)))
        more=choose(paths,x).reshape(len(paths),2,len(follow),len(x))
        np.testing.assert_array_equal(choose(s[:,0],x).reshape(2,len(follow),len(x)),labels[p][:,follow])
        release.append([table(pair,y)[0] for pair in more])
    return dict(grid=grids,acc=acc,future=np.asarray(release),fingerprint=digest(dict(state=rep)),x=digest(dict(x=x)))
def proposals(i,j,dev=False):
    state=init(i,j,dev)
    u=key(i,j) if not dev else 700+i*4+j
    pr=policy(state,ages[j],u)
    return dict(**pr,source=digest(dict(state=state)))
def experiment(i,j,dev=False,steps=64):
    pr=proposals(i,j,True) if dev else dict(np.load(fname('pre',i,j)))
    state=init(i,j,dev)
    assert pr['source']==digest(dict(state=state))
    u=key(i,j) if not dev else 700+i*4+j
    return observe(state,ages[j],u,pr['mask'],n=4 if dev else trials,dev=dev,steps=steps)
def seal(tag):
    h=hashlib.sha256()
    for i in range(128):
        for j in range(3):
            r=dict(np.load(fname(tag,i,j)))
            h.update(digest(r).encode())
    return h.hexdigest()
def run(tag,k=0,m=1):
    tic=time.process_time()
    if tag=='smoke':
        out=experiment(k,1,True,steps=4)
        print('smoke',out['grid'].shape,out['future'].shape,digest(out),time.process_time()-tic)
        return
    if tag=='dev':
        out=experiment(k,2,True)
        print('dev',out['grid'].shape,out['future'].shape,digest(out),time.process_time()-tic)
        return
    if tag=='seal':
        print('hashes',seal('pre'),seal('post') if fname('post',127,2).exists() else '')
        return
    assert tag in ('pre','post')
    if tag=='post':print('forecasts',seal('pre'),flush=True)
    for i in range(k,128,m):
        for j in range(3):
            if fname(tag,i,j).exists():continue
            out=(proposals if tag=='pre' else experiment)(i,j)
            writeout(tag,i,j,out)
        print('done',i,tag,round(time.process_time()-tic,2),flush=True)
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
