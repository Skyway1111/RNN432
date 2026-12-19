"""Integrate the six top placements per context. All adjacent arms share exact empirical marginals."""
import itertools
from response import *

PERMS=np.array(list(itertools.permutations(range(3))))


def orbit(x):
    ids=(-x).argsort(1)[:,:3]
    y=np.take_along_axis(x,ids,1)
    z=np.repeat(x[:,None],6,1)
    slots=ids[:,PERMS]
    z[np.arange(len(x))[:,None,None],np.arange(6)[None,:,None],slots]=y[:,None]
    close=y[:,0]-y[:,1]<=y[:,1]-y[:,2]
    return z,slots,close


def edges(swap):
    k=np.where((PERMS[:,swap][:,None]==PERMS[None]).all(2))[1]
    i=np.flatnonzero(k>np.arange(6))
    return i,k[i]


def paired(w,x,coin,mask,check=False):
    z,slots,close=orbit(x)
    n=len(x)
    g=np.empty((n,6,432))
    for j in range(6):
        g[:,j]=rows_uncentered(w,z[:,j])
    u=g.reshape(-1,432)
    u-=u.mean(0)
    base=u.T@u/len(u)
    color=colors(np.asarray(mask))
    def swaps(k):
        i,j=edges([1,0,2] if k==0 else [0,2,1])
        diff=g[:,i]-g[:,j]
        p=(2+color[slots[:,i,k]]+color[slots[:,i,1]])*.25
        if check:
            np.testing.assert_array_equal(z[:,j].reshape(-1,10),mate(z[:,i].reshape(-1,10),'A' if k==0 else 'B'))
        return diff,p
    def lower(d):
        q=d.reshape(-1,432)
        return q.T@q/(6*n)
    a,pa=swaps(0)
    b,pb=swaps(2)
    c=np.where(close[:,None,None],a,b)
    win=np.sqrt(np.where(close[:,None],pa,pb))
    da,db,dc,dp=lower(a),lower(b),lower(c),lower(c*win[:,:,None])
    kernels=[base,2*base,2*base-da,2*base-db,2*base-dc,2*base-(da+db-dc)]
    center=g[:,0]-g[:,0].mean(0)
    for m in ('F','L'):
        h=rows(w,mate(x,m,coin//2))
        h+=center
        kernels.append(.5*(h.T@h)/len(h))
    kernels.extend((2*base-dp,2*base-(dc-dp)))
    if check:
        flat=z.reshape(-1,10)
        for j,q in enumerate(members(flat,np.zeros(len(flat),int),mask)):
            if BRANCH[j+2] in ('L','F'):continue
            grad=rows(w,q)
            h=.5*(grad+u)
            actual=h.T@h/len(h)
            if j+2 in (8,9):
                r=list(members(flat,np.ones(len(flat),int),mask))[j]
                z1=.5*(u+rows(w,r))
                actual+=z1.T@z1/len(z1)
            else:actual*=2
            np.testing.assert_allclose(actual,kernels[j+2],rtol=1e-9,atol=1e-9)
        print('six placements and conditional covariance agree with explicit paired gradients')
    return np.stack(kernels)


def rows_uncentered(w,x):
    h,p=field.states(w,x)
    p[np.arange(len(x)),x.argsort(1)[:,-2]]-=1.
    return jumps.rows(w,x,h,p,h[1:]>0)


def estimate(state,age,mask,seed,n,nh):
    w=unpack(state[0])
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,10))
    coins=rng.integers(8,size=n)
    kernels=paired(w,x,coins,mask)
    q=project(kernels,gram(w,rng.normal(size=(nh,10))),state.astype(float),age)
    return dict(**q)


def trial(n,nh):
    d=load(CACHE/'dev32_65536.npz')
    z=d['snap'][:8,0][:,[1,2,4,5]]
    masks0=masks(DEV+787,len(z))
    rng=np.random.default_rng(DEV+1040)
    paired(unpack(z[0,0,0]),rng.normal(size=(256,10)),rng.integers(8,size=256),masks0[0],True)
    from local_report import compare,R,O
    qs=[]
    for i,(states,mask) in enumerate(zip(z,masks0)):
        qs.append([estimate(st,t,mask,[DEV+820+i,t],n,nh)['full'] for t,st in zip(AGES,states)])
        print('pilot',i,'CPU',process_time())
    base=load(CACHE/'local_fore.npz')
    obs=load(CACHE/'local_trial.npz')
    for sites in (R,O):
        standard=compare(base,obs,sites)
        refined=compare(dict(full=np.array(qs),cheap=base['cheap']),obs,sites)
        for pair,r in refined.items():
            mse=lambda x:((r['y']-x)**2).mean((0,3))
            print('orbit',sites,pair,'ratio to ordinary, oracle, diag averaged across sites; rows age, h=16')
            print(np.stack([mse(r['full'])[:,2]/mse(x)[:,2] for x in
                            [standard[pair]['full'],r['oracle'],r['diag']]],1).round(3))


if __name__=='__main__' and sys.argv[1]=='dev':trial(*map(int,sys.argv[2:]))


def forecast_chunk(begin,end):
    d=load(ROOT/'prefix.npz')
    out=[]
    for i in range(begin,end):
        w=d['state'][i]
        mask=d['mask'][i]
        rows=[]
        for state,t in zip(w,AGES):
            rng=np.random.default_rng([PROBE+1400+i,t])
            x=rng.normal(size=(8192,10))
            coins=rng.integers(8,size=len(x))
            z=unpack(state[0])
            kernel=paired(z,x,coins,mask)
            q=project(kernel,gram(z,rng.normal(size=(2048,10))),state.astype(float),t)
            v=kernel.diagonal(axis1=1,axis2=2).copy()
            c,j=sites(z)
            sections=[slice(16,272),slice(16+16*c,32+16*c),16+17*c,16+16*c+j,slice(272,None)]
            power=np.stack([v[:,part].reshape(len(v),-1).sum(1) for part in sections],1)
            q['rho']=power[2:]/np.maximum(power[0],1.e-30)-1
            q['diag']=v
            rows.append(q)
        out.append({k:np.stack([r[k] for r in rows]).astype('f') for k in rows[0]})
        if (i+1)%8==0: print('blind local',i+1,'CPU',round(process_time(),2))
    save_results(f'local_pred{begin}',out)


if __name__=='__main__' and sys.argv[1]=='freeze':
    forecast_chunk(*map(int,sys.argv[2:]))
