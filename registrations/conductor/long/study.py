"""Preregistered slope, velocity and hidden scaling experiment #1867."""
from core import *
from scipy.special import erf
from tempfile import gettempdir
OUT=BASE/'held'
def spectrum(theta,v,eta):
    D=c.FREQUENCY/(np.sqrt(v)+1.e-8)
    J=c.jac(theta)[:,4:]
    M=(J*D[:,None,:])@J.transpose(0,2,1)
    A,B,l,cent=c.coord(theta)
    S=A+B
    return np.linalg.eigh(M*(c.H0*S*eta)[:,None,None])
def forecast(states,lr,rule,stamps):
    opts=np.repeat(np.array([policy()],float),len(states),axis=0)
    stops=sorted(set(t-AGE-j for t in stamps for j in (0,2048)))
    ids=[stops.index(t-AGE) for t in stamps]
    a=c.forecast(states,AGE,opts,stops,rule,256,schedule=lr[:stops[-1]])
    theta=a.theta[:,ids].reshape(-1,8)
    v=a.v[:,ids].reshape(-1,8)
    d,U=spectrum(theta,v,np.tile(lr[np.array(stamps)-AGE-1],len(states)))
    z=a.covariance[:,ids].reshape(-1,2,2)
    e=a.offset[:,ids].reshape(-1,2)
    r2=(z.trace(axis1=1,axis2=2)+(e*e).sum(1))/2
    dz=U.transpose(0,2,1)@z@U
    velocity=2*(dz.diagonal(axis1=1,axis2=2)*d*(.1/1.9)).sum(1)
    geom=o.solve(states[:,0])
    errors=a.error(1-geom['first'])[:,ids]
    def unflat(x):return x.reshape(len(states),len(ids),*x.shape[1:])
    return dict(w=a.weights(states[:,0])[:,ids],small=unflat(np.c_[r2,velocity,d]),error=errors,valid=a.valid)
def pre(p,seeds,taps=TAPS):
    clock=process_time()
    p.mkdir(exist_ok=True)
    st=np.stack([next(o.checkpoints(int(s),[AGE])) for s in seeds])
    mask=np.array([o.eligible(w) for w in st[:,0]])
    print('eligible',mask.sum(),'of',len(st),'time',process_time()-clock,flush=True)
    lr=rates()
    data=dict(seeds=seeds,mask=mask,init=st,taps=taps)
    for j,key in enumerate(LABELS[:3]):
        moments=taps[taps<=(TOTAL if j<2 else FORK)]
        for rule in ['full','linear','nobend']:
            if j and rule!='full':continue
            row=forecast(st[mask],lr[:,j],rule,moments)
            print(key,rule,'valid',row['valid'].sum(),'of',mask.sum(),'secs',round(process_time()-clock,2),flush=True)
            for tag,value in row.items():data[f'{key}_{rule}_{tag}']=value
    np.savez(p/'forecast.npz',**data)
    check=sha256((p/'forecast.npz').read_bytes()).hexdigest()
    (p/'sha').write_text(check)
    print('lock',check)
def postdata(trajectory,init,lr):
    rows=[];fork=np.zeros((6,3,10))
    for end,arms,x,bad,peak,params,at in trajectory:
        if at is not None:fork=at
        z=x[:,:,0].copy()
        ok=o.oriented(z)
        z[~ok]=init[0]
        b=o.solve(z.reshape(-1,10))
        r=(b['cut']-[1,-1]).reshape(2049,len(arms),2)
        r2=(r[1:]**2).mean((0,2))
        vel=(np.diff(r,axis=0)**2).sum(2).mean(0)
        err=1.-b['first'].reshape(2049,len(arms))
        err[~ok]=1.
        errors=err[1:].mean(0)
        st=x[-1].copy()
        st[~ok[-1]]=init
        th,_,v=c.pack(st,end)
        d,U=spectrum(th,v,lr[end-AGE-1,arms])
        def spread(y):
            z=np.full((len(LABELS),*y.shape[1:]),np.nan)
            z[arms]=y
            return z
        rows.append(dict(state=spread(st),error=spread(errors),small=spread(np.c_[r2,vel,d]),
            peak=spread(peak),bad=spread(bad),tie=spread(b['tie'].reshape(2049,len(arms)).max(0))))
    return dict(**{k:np.stack([r[k] for r in rows]) for k in rows[0]},fork=fork,parameters=params)
def locked(p):
    assert sha256((p/'forecast.npz').read_bytes()).hexdigest()==(p/'sha').read_text()
    return dict(np.load(p/'forecast.npz'))
def post(p,index,count):
    t=process_time()
    src=locked(p);lr=rates()
    ix=np.flatnonzero(src['mask'])[index::count]
    for j,k in enumerate(ix):
        s=src['seeds'][k]
        f=p/f'{s}.npz'
        if f.exists():continue
        start=src['init'][k]
        result=postdata(evolve(s,start,lr,src['taps']),start,lr)
        tmp=f.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,seed=s,**result)
        tmp.replace(f)
        print('complete',index,j,s,len(ix),round(process_time()-t,2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        p=BASE/'pilot'
        pre(p,[3310000,3310001],TAPS[:2])
        post(p,0,1)
        a=locked(p)
        for s in a['seeds'][a['mask']]:
            h=dict(np.load(p/f'{s}.npz'))
            print(s,h['small'].shape,h['error'][:,:3].round(6))
    elif sys.argv[1]=='pre':pre(OUT,np.array(KEYS))
    elif sys.argv[1]=='post':post(OUT,*map(int,sys.argv[2:]))
