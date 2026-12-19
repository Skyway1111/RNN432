from spread_pair import *
def paired(Q,U,sc,prefix,rank,seed,passes=4,random=192,flex=0.):
    rng=np.random.default_rng(seed)
    x,y=[d[2][:,:rank] for d in Q]
    M=len(x)
    # row normals at fixed spectral amplitudes
    C=np.concatenate([x*w for w in prefix])
    J=np.concatenate([y*w for w in prefix])
    signs=rng.choice([-1.,1.],(random,rank))
    f0=np.abs(C@signs.T).sum(0);p0=np.abs(J@signs.T).sum(0)
    f=np.median(f0);p=np.median(p0)
    assert f>0 and p>0
    C/=f;J/=p
    A=sc[:,None]*U[:,:rank]*prefix[0]
    B=U[:,:rank]*prefix[0]/sc[:,None]
    A/=np.linalg.norm(A);B/=np.linalg.norm(B)
    q=np.array([1.,-1.,1.,-1.,1.,-1.])[:,None]
    kind=np.arange(6)[:,None]
    def quality(c,j,w,m):
        z=np.where(kind<2,j,np.where(kind<4,c,j/c.clip(min=1e-12)))
        a=np.where(kind<2,c,j)
        penalty=np.maximum(np.abs(np.log(a))-.018,0.)*(kind<4)
        cost=np.abs(np.log(w))+np.abs(np.log(m))
        return q*np.log(z)-4.*penalty-flex*cost
    mats=(C,J,A,B)
    def statistics(u,v,w,m):
        return np.stack([np.abs(u).sum(0),np.abs(v).sum(0),np.einsum('ij,ij->j',w,w),np.einsum('ij,ij->j',m,m)])
    st=statistics(*(a@signs.T for a in mats))
    score=quality(*st)
    n=4
    orig=signs[np.argsort(-score,axis=1)[:,:n]].reshape(-1,rank)
    seedq=orig.T.copy()
    data=[a@seedq for a in mats]
    curr=statistics(*data)
    origstat=curr.copy()
    best=quality(*curr.reshape(4,6,n)).ravel()
    for j in range(passes):
        for i in rng.permutation(rank):
            nxt=[v-2*M[:,i,None]*seedq[i] for M,v in zip(mats,data)]
            new=statistics(*nxt)
            gain=quality(*new.reshape(4,6,n)).ravel()
            keep=gain>best
            if np.any(keep):
                seedq[i,keep]*=-1.
                best[keep]=gain[keep]
                curr[:,keep]=new[:,keep]
                for a,b in zip(data,nxt):a[:,keep]=b[:,keep]
    keys=np.arange(6)*n+np.argmax(best.reshape(6,n),axis=1)
    result=seedq[:,keys].T
    result*=rng.choice([-1.,1.],(6,1))
    return result,curr[:,keys],origstat[:,::n]
def test(s,age,r=80):
    q,a,b,dt,sc,H,lam,U,Q=example(s,age,m=1024)
    v=waves(lam,dt,age)
    for length in [1,4]:
        signs,stat,trial=paired(Q,U,sc,v[:length,:r],r,s,passes=3,flex=.25)
        print(s,age,length,'score init',np.round(trial,2),'selected',np.round(stat,2))
        for N in [1,4,16]:
            val=[]
            for a in Q:
                size=sum(abs((signs*wave)@a[2][:,:r].T).sum(1) for wave in v[:N,:r])
                val.append(size[::2]/size[1::2])
            print('effect',N,np.round(val,2))
if __name__=='__main__':
    tic=process_time()
    for s in map(int,sys.argv[1:]):
        test(s,4096)
        print('CPU',process_time()-tic,flush=True)
