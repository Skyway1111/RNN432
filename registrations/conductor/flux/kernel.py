from trial import *
from scipy.linalg import eigh
from scipy.stats import rankdata

def training(w,count,seed):
    rng=np.random.default_rng(seed)
    rows=[]
    for j in range(0,count,2048):
        x=rng.normal(size=(min(2048,count-j),10))
        y=x.argsort(1)[:,-2]
        rows.append(jumps.rows(w,x,*jumps.residuals(w,x,y)))
    return np.concatenate(rows)
def kernel(state,t,count,seed,batch=1024):
    w,m,v=state
    F=training(field.unpack(w,16,10),count,seed)
    eta=response.rates(16,t,1)[0]
    P=eta/(np.sqrt(v/(1-.999**t))+1e-8)
    G=F.mean(0)
    F-=G
    V=-.1*F*P
    cov=(2./(batch*(len(V)-1)))*(V.T@V)
    mu=-P*(.9*m+.1*G)
    return mu,cov,G,F
def integral(d,frac=1.):
    f,J=d['f'],d['J']
    r=np.random.default_rng(883413)
    if frac<1.:
        keep=r.random(len(J))<=frac
        f,J=f[keep]/frac,J[keep]
    return J.T@(f[:,None]*J)
def eigens(cov,rank=48):
    v,U=eigh(cov)
    return U[:,-rank:]*np.sqrt(v[-rank:].clip(0))
def rates(d,cov,S,full=True,rank=48):
    J=d['J']
    if full:
        C=eigens(cov,rank)
        y=np.column_stack([np.linalg.norm(J@(C*s[:,None]),axis=1) for s in S])
    else:
        y=np.column_stack([np.sqrt(((J*s@cov)*(J*s)).sum(1).clip(0)) for s in S])
    return cond(d['p'],d['q'],y,d['y'],d['f']*np.sqrt(2/np.pi))
def signrate(d,cov,S):
    # Each block takes either the first or second batch as a whole. Reuse every column shift.
    J=d['J']; C=eigens(cov)
    y=J@C
    tmp=[]
    for s in S:
        ix=np.flatnonzero(s<0)
        z=y-(2*J[:,ix])@C[ix] if len(ix) else y
        tmp.append(np.linalg.norm(z,axis=1))
    return cond(d['p'],d['q'],np.stack(tmp,1),d['y'],d['f']*np.sqrt(2/np.pi))
def summarise(a):
    # First, second and third axes are source winner, other winner and true label.
    return np.c_[a.sum((1,2,3)),a.diagonal(axis1=-1,axis2=-2).sum((1,2))+a.diagonal(axis1=-1,axis2=-3).sum((1,2))]
def classes():
    z=np.zeros(432,int)
    z[:16]=1;z[16:272]=2;z[272:]=3
    names=['native','a','R','O']
    masks=[z==i for i in range(4)]
    for tag in ['row','column','out','unit']:
        for i in range(16):
            q=np.zeros(432,bool)
            if tag in ('row','unit'):q[16+16*i:32+16*i]=True
            if tag=='column':q[16+i:272:16]=True
            if tag in ('out','unit'):q[272+i::16]=True
            if tag=='unit':q[i]=True
            masks.append(q);names.append(tag+str(i))
    return names,1.-2*np.array(masks,dtype=float)
def post(state,age,raw):
    w,m,v=state
    g=raw.reshape(2,-1,1024,432).mean(2)
    w1=w*(1-.001*response.rates(16,age,1)[0])
    upd=-response.rates(16,age,1)[0]*(.9*m+.1*g)/(np.sqrt((.999*v+.001*g*g)/(1-.999**(age+1)))+1.e-8)
    return w1+upd
def actual(state,age,seed,S,n,K):
    w=field.unpack(state[0],16,10)
    raw=training(w,2*n*1024,seed)
    A,B=post(state,age,raw)
    x=np.random.default_rng(seed+120).normal(size=(K,10))
    y=x.argsort(1)[:,-2]
    outcomes=[]
    for s in S:
        P,Q=np.where(s>0,A,B),np.where(s>0,B,A)
        table=[]
        for p,q in zip(P,Q):
            left=classify(field.unpack(p,16,10),x)
            right=classify(field.unpack(q,16,10),x)
            flip=left!=right
            z=np.bincount((100*left+10*right+y)[flip],minlength=1000).reshape(10,10,10)
            table.append(z)
        outcomes.append(table)
    return np.stack(outcomes)/K,A-B
def development(seed,age,n,K,batch_count):
    tic=time.process_time()
    state=initial(seed,age)
    w=field.unpack(state[0],16,10)
    d=draw(w,n,883422)
    mu,C,g,F=kernel(state,age,8192,883421)
    B=integral(d)
    names,S=classes()
    E=C*B
    eig=np.linalg.eigvalsh(C)
    val=np.sqrt((S*(S@E)).sum(1))
    sens=summarise(signrate(d,C,S))
    print('cov top 1,8,48',np.cumsum(eig[::-1])[[0,7,47]]/np.trace(C))
    print('pairs',np.round(100*sens[:4,0],2),'RMS ratio',(val[:4]/val[0]).round(2),'RMS vs diag',np.sqrt(E.sum()/E.trace()),flush=True)
    picks=[0,1,2,3]
    for j in range(4):
        sl=np.arange(4+j*16,20+j*16)
        ids=sl[sens[sl,0].argsort()[[0,-1]]]
        picks.extend(ids)
        print('choice',np.array(names)[ids],np.round(100*sens[ids,0],3), 'RMS ordering',spearmanr(sens[sl,0],val[sl]).statistic.round(3))
    random=np.random.default_rng(883423).choice([-1.,1.],432)
    test=np.vstack([S[picks],random])
    p=summarise(rates(d,C,test,False))
    print('rank effect vs full',np.round((sens[picks,0]/p[:-1,0]),3),'time',time.process_time()-tic,flush=True)
    a,diff=actual(state,age,883424,test,batch_count,K)
    ref=summarise(a.mean(1))
    print('model',seed,age,'forecast actual (%)')
    print(np.round(np.c_[p*100,ref*100,p[:,0]/ref[:,0]],4))
    print('time',time.process_time()-tic,flush=True)
if __name__=='__main__':development(865000,*map(int,sys.argv[1:]))
