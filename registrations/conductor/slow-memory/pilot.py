"""Decision-preserving transplantation after reversing the order of step sizes."""
from parts import *
from pathlib import Path
HERE=Path(__file__).parent
def combo(N,R,select):
    # N and R shape (models,3,10), keep N moment array except when specified.
    z=N.copy()
    z[:,0]=weights(N[:,0],R[:,0],select)
    return z
def construct(N,R):
    # Basis N R H gauge, F slope, U combined, V W-only, Z width+S, B readout contrast, Q combined reciprocal.
    H=gauge(N,R[:,0,:2]/N[:,0,:2])
    F=combo(N,R,'f')
    U=gauge(F,R[:,0,:2]/N[:,0,:2])
    V=combo(N,R,'af')
    Z=combo(N,R,'Sl')
    B=N.copy();B[:,0,6:]=R[:,0,6:]
    # Match both final slopes and retune recurrent weights while holding input gains fixed.
    C=combo(N,R,'fS')
    Q=gauge(combo(R,N,'f'),N[:,0,:2]/R[:,0,:2])
    J=combo(N,R,'S')
    return np.stack([N,R,H,F,U,V,Z,B,C,Q,J],1)
def generate(arms,age,schedule='full',block=1024):
    n,m=arms.shape[:2]
    row=arms.reshape(-1,3,10)
    opts=np.repeat(np.array([policy()],float),len(row),axis=0)
    stops=[int(t)-age for t in [393216,524288,1048576] if t>age]
    est=c.forecast(row,age,opts,stops,schedule,block)
    assert est.valid.all()
    return est.weights(row[:,0]).reshape(n,m,len(stops),10).transpose(0,2,1,3)
def table(p,names):
    T=geo(p)
    N=p[:,0]
    R=p[:,1]
    denom=((N-R)**2).sum()
    for j,name in enumerate(names):
        x=p[:,j]
        errs=lambda tag:np.mean((T[tag][:,j]-T[tag][:,1])**2)/np.mean((T[tag][:,0]-T[tag][:,1])**2)
        print(name,np.round([((x-R)**2).sum()/denom,((x-N)**2).sum()/denom,errs('f'),errs('S'),errs('l'),errs('cut')],7),flush=True)
def run(n,age,block):
    tic=process_time()
    a,b=load(OUT)
    ix=list(TAPS).index(age)
    s=b['state'][:n,ix]
    t=b['state'][:n,-1,:2,0]
    u=construct(s[:,0],s[:,1])
    print('computed',u.shape,'CPU',process_time()-tic,flush=True)
    p=generate(u,age,block=block)
    print('forecast',p.shape,'CPU',process_time()-tic,flush=True)
    names='NRHFUVZBCQJ'
    print('age',age,'names',names)
    table(u[:,:,0],names)
    print('final predicted')
    table(p[:,-1],names)
    rel=lambda a,b:((a-b)**2).sum()/(b*b).sum()
    print('targeted R−N forecast/persistence',*[rel(y[:,1]-y[:,0],t[:,1]-t[:,0]) for y in [p[:,-1],u[:,:,0]]])
    np.savez_compressed(HERE/f'prism{age}_{n}.npz',curr=u,p=p,t=t,names=names)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
