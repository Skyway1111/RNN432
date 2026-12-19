from kernel import *
from scipy.special import ndtr
def correlation(H,C):
    E=H*C
    return E/E.sum() if E.sum()>1e-30 else np.eye(len(E))/len(E)
def quadratic(E,S):
    return np.einsum('ij,ij->i',S@E,S)
def cuts(E,rng,n=5,passes=6):
    # minimize over permutations of the source batch, including a native start
    S=rng.choice([-1.,1.],(n,432));S[0]=1.
    Z=S@E
    for _ in range(passes):
        for j in rng.permutation(len(E)):
            improve=S[:,j]*Z[:,j]>E[j,j]+1.e-16
            step=-2.*S[:,j]*improve
            S[:,j]+=step
            Z+=step[:,None]*E[j]
    return S
def acts(d):
    i,j=d['p'],d['q']
    return np.eye(10)[i]+np.eye(10)[j]
def gram(d,sel):
    J,f=d['J'],d['f']
    return J.T@((f*sel)[:,None]*J)
def choice(H1,H,C,rng):
    H0=H-H1
    A,B=correlation(H1,C),correlation(H0,C)
    u=cuts(A-.5*B,rng)
    v=cuts(B-.5*A,rng)
    X,Y=quadratic(A,u),quadratic(B,u)
    Z,W=quadratic(A,v),quadratic(B,v)
    return np.stack([u[np.argmin(X-.5*Y)],v[np.argmin(W-.5*Z)]])
def project(d,w,C,target=9,seed=883500):
    hit=acts(d)[:,target]
    H1=gram(d,hit);H=integral(d)
    rng=np.random.default_rng(seed)
    E=correlation(H,C)
    S=cuts(E,rng)
    low=S[quadratic(E,S).argmin()]
    U=choice(H1,H,C,rng)
    native=np.ones(432)
    plain=native.copy();plain[272+target*16:288+target*16]=-1.
    idea=np.vstack([native,low,U,plain,1-2*(np.arange(432)>=272),rng.choice([-1.,1.],432)])
    val=quadratic(E,idea)
    return idea,val,H1,H
def targets(M,target):
    a=M.sum((-1,-2,-3))
    b=M[...,target,:,:].sum((-1,-2))+M[...,:,target,:].sum((-1,-2))
    return np.stack([a,b,a-b],-1)
def check(s,age,n,K,count,target=9):
    state=initial(s,age)
    w=field.unpack(state[0],16,10)
    tic=time.process_time()
    d=draw(w,n,883501)
    mu,C,G,F=kernel(state,age,8192,883502)
    S,val,H1,H=project(d,w,C,target)
    estimate=rates(d,C,S,False)
    Z=targets(estimate,target)
    print('pred', (100*Z).round(3), 'relative', (Z/Z[0]).round(3), 'RMS', np.sqrt(val).round(3),flush=True)
    table,diff=actual(state,age,883503,S,count,K)
    v=targets(table,target).mean(1)
    print('true', (100*v).round(3),'ratio', (v/v[0]).round(3), 'selected j: %.3f vs %.3f, rest %.3f vs %.3f'%(v[2,1]/v[3,1],Z[2,1]/Z[3,1],v[2,2]/v[3,2],Z[2,2]/Z[3,2]))
    print('cost',time.process_time()-tic,flush=True)
if __name__=='__main__':check(*map(int,sys.argv[1:]))
