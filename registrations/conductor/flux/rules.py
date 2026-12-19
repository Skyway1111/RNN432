"""Candidate pre-batch forecasts, controls for partitioned updates."""
from match import *
from scipy.special import logsumexp
from scipy.stats import spearmanr
import hashlib
abspath=Path(__file__).resolve().parent
def sweep_rates(d,C,S,rank=64):
    J,p,q,f,y=[d[k] for k in ('J','p','q','f','y')]
    # For each interface the two possible directions are symmetrical.
    V=eigens(C,rank)
    P=V.T@V
    assert np.min(P.diagonal())>0
    z=(C.diagonal()-np.einsum('ij,ij->i',V,V)).clip(min=0.)
    error=(J*J)@z
    base=J@V
    table=[]
    for s in S:
        if np.sum(s)>400:
            ix=np.flatnonzero(s<0)
            H=base-2*J[:,ix]@V[ix] if len(ix) else base
        else:
            H=J@(s[:,None]*V)
        table.append(np.sqrt(np.einsum('ij,ij->i',H,H)+error))
    return cond(p,q,np.column_stack(table),y,f*np.sqrt(2/np.pi))
def strip(w,x):
    h=field.states(w,x)[0]
    z=h[-1]@w.Wo.T
    ids=np.argsort(z,axis=1)
    q,p=ids[:,[-2,-1]].T
    y=x.argsort(1)[:,-2]
    gap=np.take_along_axis(z,ids[:,-1:],axis=1)[:,0]-z[np.arange(len(z)),q]
    one=np.eye(10)[q]-np.eye(10)[p]
    J=jumps.rows(w,x,h,one,h[1:]>0)
    return dict(p=p,q=q,y=y,J=J,gap=gap,logits=z)
def band(d,q=.0625):
    # uniform kernel over a strip around all decision surfaces
    idx=np.argsort(d['gap'])[:int(q*len(d['p']))]
    return dict(**{k:d[k][idx] for k in ['p','q','y','J']},f=np.ones(len(idx))/(2*len(d['p'])*d['gap'][idx[-1]]))
def steering(T,rng,C):
    (a,b,c,d),s=unroll(T,C,rng)
    return np.stack([a,b,c,d])
def select_cell(E,group):
    gain=quadratic(E,group)
    return np.argmin(gain)
def residual_cost(H,C,S):
    return np.sqrt(quadratic(H*C,S).clip(0))
def policy(state,age,u,detail=False):
    t0=time.process_time()
    w=field.unpack(state[0],16,10)
    target=u%10
    d=draw(w,320,[883640,u])
    _,C,mu,F=kernel(state,age,8192,[883641,u])
    sel=acts(d)[:,target]
    T=matrices(d,C,F,target)
    rng=np.random.default_rng([883642,u])
    A,B,L,K=steering(T,rng,C)
    sample=np.random.default_rng([883643,u]).normal(size=(16384,10))
    r=strip(w,sample)
    b=band(r)
    t=matrices(b,C,F,target)
    A1,B1,L1,_=steering(t,np.random.default_rng([883642,u]),C)
    H,K0=response.curvature(w,sample[:1024])
    tH=correlation(H,C)
    e=cuts(tH,rng,8); low_H=e[quadratic(tH,e).argmin()]
    _,Q=classes()
    rows=Q[4:20]
    selected=[select_cell(E,rows) for E in (T[2],T[0],tH)]
    main,rowtar,rowH=selected
    size=np.linalg.norm(w.Wh,axis=1).argmax()
    mass=np.diag(C)[16:272].reshape(16,16).sum(1)
    heavy=np.argmax(mass)
    random=rng.permutation(L); flip=rng.choice([-1.,1.],432)
    # One-flip after complement normalization per cluster if fewer than half.
    out=np.ones(432);out[272+16*target:288+16*target]=-1
    permutation=np.arange(432)
    for i,j in ((0,16),(16,272),(272,432)):
        permutation[i:j]=rng.permutation(permutation[i:j])
    S=np.vstack([Q[0],L,random,K,low_H,L1,A,B,A1,B1,A[permutation],B[permutation],Q[2],rows[main],rows[rowtar],rows[rowH],rows[heavy],out,rows[size]])
    names=['N','L','random','C','H','strip','A','B','stripA','stripB','permA','permB','R','row','target','rowH','heavy','oneO','rownorm']
    forecast=sweep_rates(d,C,S)
    strip1=sweep_rates(b,C,S)
    if detail:
        print('names:',names)
        for k,v in zip(names,targets(forecast,target)/targets(forecast,target)[0]):print(k,v.round(3))
        print('rank',np.round((forecast.sum((1,2,3))/rates(d,C,S,False).sum((1,2,3))),3))
    ref=forecast.sum((1,2,3))
    energies=np.stack([residual_cost(h,C,S) for h in (F.T@F/len(F),H,K0,integral(d))])
    print('seed',u,'target',target,'n target',int(sel.sum()),'totals',np.round(ref[[0,1,6,7]],4),'AB',np.round(targets(forecast,target)[6]/targets(forecast,target)[7],2),'time',round(time.process_time()-t0,3),flush=True)
    return dict(mask=S,exact=forecast,strip=strip1,name=names,metric=energies,picked=[*selected,heavy,size],dead=d['dead'],n=len(sel),offset=target,target_n=sel.sum(),target_s=acts(b)[:,target].sum())
def pilot(i):
    t=[2048,4096,16384][i%3]
    state=initial(865000+i,t)
    v=policy(state,t,i,detail=i==0)
    return v
if __name__=='__main__':
    for i in range(int(sys.argv[1])):pilot(i)
