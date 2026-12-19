from steer import *
def matrices(d,C,F,c=9):
    H1=gram(d,acts(d)[:,c]); H=integral(d)
    loss=F.T@F/len(F)
    return np.array([correlation(a,C) for a in (H1,H-H1,H,loss)])
def batchcuts(energy,rng,starts=5,passes=5):
    # solve several group tradeoffs independently with the same initial signs
    G=len(energy)
    X=rng.choice([-1.,1.],(starts,432))
    X[0]=1.
    S=np.tile(X,(G,1,1))
    V=S@energy
    for _ in range(passes):
        for j in rng.permutation(432):
            improve=S[:,:,j]*V[:,:,j]>energy[:,j,j,None]+1.e-16
            if improve.any():
                step=-2*S[:,:,j]*improve
                S[:,:,j]+=step
                V+=step[:,:,None]*energy[:,j,None,:]
    return S
def unroll(terms,cov,rng):
    A,B,E,L=terms
    mult=np.array([.1,.2,.3,.4,.5,.65,.8,1.])[:,None,None]
    use=np.concatenate([A-mult*B,B-mult*A,E[None],L[None]])
    S=batchcuts(use,rng)
    opt1, opt2=8*4,16*4
    idx=np.arange(len(S))
    obj=np.einsum('ijk,ijk->ij',S@use,S)
    pick=np.argsort(obj,axis=1)
    best=S[idx,pick[:,0]]
    keep=S[idx[:,None],pick[:,:4]].reshape(-1,432)
    ax=keep[:opt1]; bx=keep[opt1:opt2]
    def scores(u):return np.sqrt(np.maximum(np.einsum('ai,eij,aj->ea',u,terms,u,optimize=True),0.))
    ra,rb=scores(ax),scores(bx)
    jump=np.log(rb[:,None,:]/ra[:,:,None])
    # Prefer equal total movement and equal empirical Fisher energy.
    good=(jump[0]>0)&(jump[1]<0)
    value=jump[0]-jump[1]-.18*abs(jump[0]+jump[1])-4*abs(jump[2])-1.5*abs(jump[3])
    a,b=np.unravel_index(np.argmax(value+good*.1),value.shape)
    return np.vstack([ax[a],bx[b],best[-2:]]),np.array([ra[:,a],rb[:,b]])
def pilot(s,age,n,K,count,target=9):
    state=initial(s,age)
    tic=time.process_time()
    w=field.unpack(state[0],16,10)
    d=draw(w,n,883521)
    _,C,g,F=kernel(state,age,8192,883522)
    rng=np.random.default_rng(883523)
    T=matrices(d,C,F,target)
    S,score=unroll(T,C,rng)
    S=np.vstack([np.ones(432),S,rng.choice([-1.,1.],432)])
    print('forecast selected vs recovered extremes',score.round(3),'cpu',round(time.process_time()-tic,3))
    pred=targets(rates(d,C,S,False),target)
    obs,diff=actual(state,age,883520,S,count,K)
    counts=targets(obs,target)
    v=counts.mean(1)
    print('relative disagreement overall, target & rest. rows native, suppress target, favor, intercept, loss, random')
    print(np.round(np.c_[pred/pred[0],v/v[0]],3))
    print('forecast and actual target contrast, all, rest, target ratio', np.round(np.c_[pred[1]/pred[2],v[1]/v[2]],3).T)
    print('cost',time.process_time()-tic,flush=True)
if __name__=='__main__':pilot(*map(int,sys.argv[1:]))
