from sweep import *
from az import jumps,response
from scipy.stats import spearmanr
R=Path(__file__).resolve().parents[1]
def initial(s,age):
    f=np.load(R/'native'/f'prefix_{s}_16_10.npz')
    return f['states'][(512,1024,2048,4096,8192,16384).index(age)].astype(float)
def move(state,t,seed):
    w,m,v=state
    x=np.random.default_rng(seed).normal(size=(1024,10))
    y=x.argsort(1)[:,-2]
    q=field.unpack(w,16,10)
    g=jumps.gradient(q,x,*jumps.residuals(q,x,y))
    u=.9*m+.1*g
    vv=.999*v+.001*g*g
    scale=response.rates(16,t,1)[0]/((np.sqrt(vv/(1-.999**(t+1)))+1.e-8)*(1-.9**(t+1)))
    return -scale*u
def mixed(state,t,seed):
    rng=np.random.default_rng(seed)
    updates=[move(state,t,seed+j) for j in range(4)]
    real=np.stack(updates)
    sizes=np.linalg.norm(real,axis=-1)[:,None]
    org=np.stack([v*rng.choice([-1,1],len(v)) for v in real])
    mix=np.tile(real[0],(4,1))
    mix[0,16:]=0.;mix[1,:16]=0.;mix[1,272:]=0.;mix[2,:272]=0.
    mix[3,16:272]=0.
    return np.concatenate([real,org,mix])
def predict(d,moves):
    p,q,f,J,y=[d[k] for k in ['p','q','f','J','y']]
    V=J@moves.T
    return cond(p,q,V,y,f)
def cond(p,q,V,y,f):
    out=[]
    for v in V.T:
        src=np.where(v>0,p,q)
        tgt=np.where(v>0,q,p)
        out.append(np.bincount(100*src+10*tgt+y,weights=abs(v)*f,minlength=1000).reshape(10,10,10))
    return np.array(out)
def classify(w,x):
    a,r,o=w
    h=np.maximum(x[:,0,None]*a,0.)
    for col in x.T[1:]:
        h=np.maximum(h@r.T+col[:,None]*a,0.)
    return (h@o.T).argmax(1)
def observe(w,moves,n,seed):
    vs=[field.unpack(field.pack(w)+q,16,10) for q in moves]
    base=0;total=np.zeros((len(moves),10,10,10))
    rng=np.random.default_rng(seed)
    for i in range(0,n,8192):
        x=rng.normal(size=(min(n-i,8192),10))
        y=x.argsort(1)[:,-2]
        p=classify(w,x)
        base+=(p==y).sum()
        for j,v in enumerate(vs):
            b=classify(v,x)
            ids=p!=b
            total[j]+=np.bincount((p*100+b*10+y)[ids],minlength=1000).reshape(10,10,10)
    return base/n,total/n
def aggregate(data):
    all0=data.sum((-1,-2,-3))
    gain=data.diagonal(axis1=-2,axis2=-1).sum((-1,-2))
    cost=data.diagonal(axis1=-3,axis2=-1).sum((-1,-2))
    return np.stack([all0,gain,cost,all0-gain-cost,gain-cost],axis=-1)
def trial(s,age,n,K,scale=1.):
    tic=time.process_time()
    state=initial(s,age)
    w=field.unpack(state[0],16,10)
    U=mixed(state,age,883201)*scale
    d=draw(w,n,883301,check=n<=128)
    tic2=time.process_time()
    pred=predict(d,U)
    acc,truth=observe(w,U,K,883401)
    err0=aggregate(pred);err=aggregate(truth)
    print(s,age,acc,'times',tic2-tic,time.process_time()-tic2,'pred and true change, repair, damage, wrong and net in pp')
    print((np.column_stack([err0,err])*100).round(3))
    for a in (err0,err):
        print('Vs sign',a[:4,0].mean()/a[4:8,0].mean(),'cancel',a[0,0]/a[8:11,0].sum())
    print('L1(src,dst)',np.abs((pred-truth).sum(-1)).sum()/truth.sum())
if __name__=='__main__':
    trial(865000,int(sys.argv[1]),int(sys.argv[2]),2**int(sys.argv[3]),float(sys.argv[4]))
