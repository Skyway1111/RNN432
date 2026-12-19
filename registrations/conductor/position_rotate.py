from position_signal import *
from scipy.optimize import linear_sum_assignment
from numpy.linalg import norm

rot=folder/'rotate'
rot.mkdir(exist_ok=True)
edits=('untouched','down','up','scrambleDown','scrambleUp','radialDown','radialUp')
turn=np.pi/5
codes=(1,2,3) # k2 -> k1 or k3 etc
def projections(R):
    z,V=np.linalg.eig(R)
    ids=np.where(z.imag>1.e-8)[0]
    if not len(ids):return z,None,np.zeros_like(R,dtype=complex)
    i=ids[np.argmax(abs(z[ids]))]
    q=V[:,i,None]@np.linalg.inv(V)[i,None]
    return z,i,z[i]*q
def edit(p,rng,verify=False):
    a,R,o=field.unpack(p,16,10)
    z,i,component=projections(R)
    flips=rng.choice([-1.,1.],size=len(a))
    def entry(delta):return field.pack((a,R+delta,o))
    mats=[p]
    shams=[];radials=[]
    degrees=0 if i is None else np.angle(z[i])/turn
    ns=[];scalar=[];err=[]
    for side in (-1,1):
        spin=np.exp(1j*side*turn)
        D=2*((spin-1)*component).real
        radius=2*component.real
        ratio=norm(D)/max(1e-14,norm(radius))
        ns.append(norm(D)/norm(R))
        scalar.append(ratio)
        radial=-ratio*radius
        sham=D*flips[:,None]*flips[None,:]
        mats.append(entry(D));shams.append(entry(sham));radials.append(entry(radial))
        expected=z.copy()
        if i is not None:
            pair=int(np.argmin(abs(z-z[i].conjugate())))
            expected[i]*=spin
            expected[pair]=expected[i].conjugate()
        actual=np.linalg.eigvals(R+D)
        cost=abs(actual[:,None]-expected)
        err.append(cost[linear_sum_assignment(cost)].max())
        if verify:
            np.testing.assert_allclose([norm(sham),norm(radial)],norm(D),atol=1.e-11)
            assert err[-1]<1e-7
    return np.stack(mats+shams+radials),np.array([degrees,*ns,*scalar,*err])
def bodies(s,verify=False):
    v=np.load(folder/f'weights_{s}.npz')['a'][:,ages.index(1024)]
    rng=np.random.default_rng(9600000+s)
    edited,diag=map(np.stack,zip(*(edit(v[k+2],rng,verify) for k in codes)))
    return edited,diag
def one_step(v,d=16,n=10):
    # expected first head gradient, with zero head and reset optimizer
    z=v.copy();z[...,272:]=0.
    grad=descent(z.reshape(-1,432),(16,10),order=2)
    y=grad[0:,272:].reshape((*v.shape[:-1],10,16))
    return y/(np.abs(y)+1e-8)
def reset(job,edited,verify=False,stops=(1,16,64)):
    s,model=job
    flat=edited.reshape(-1,432).astype('f').astype(float)
    y=restored(job,flat,age=1024,stops=stops,verify=verify)
    return y.reshape((*edited.shape[:-1],len(stops),432))
def factors(w):
    gg=propagate(w,'first',True)
    C=deterministic(w,np.stack([row[2] for row in gg])[:,None])
    H=gg[-1][1]
    sd=np.sqrt(np.maximum(np.diag(H),0))
    q,en=shape(C,sd)
    alt=deterministic(w,np.full((10,1,16),.5))
    h,hn=shape(alt,sd)
    return q,h
def hidden(v,x):
    w=field.unpack(v,16,10)
    m,H=masks(w,x)
    c=H-H.mean(0)
    q,en=shape(x.T@c/len(x),c.std(0))
    return q
def decisions(v,x,y,b):
    w=field.unpack(v,16,10)
    H=masks(w,x)[1]
    z=H@w.Wo.T
    pred=z.argmax(1)
    binary=.5+.5*np.sign(z@b.T)*b[:,y].T
    return np.r_[(b[:,pred]==b[:,y]).mean(1),binary.mean(0),np.mean(pred==y),np.mean(np.ptp(z,axis=1)<1e-12)]
def design(s):
    a,dg=bodies(s,True)
    x=panelset(866641)
    aligned=factors(field.unpack(a[0,0],16,10))
    bo=np.stack([[np.stack(factors(field.unpack(z,16,10))) for z in w] for w in a])
    return a,dg,bo,one_step(a)
def dev_rot(s):
    x=panelset(866641)
    y=x.argsort(1)[:,-2]
    b=setup(s)[0][:5]
    a,dg,bo,guess=design(s)
    c=np.stack([[hidden(z,x) for z in w] for w in a])
    tr=reset(prepare(s),a,s==dev.start)
    # bitwise no-op arm
    raw=np.load(folder/f'weights_{s}.npz')['r']
    np.testing.assert_array_equal(tr[:,0],raw[[q+2 for q in codes],:3])
    tmp=np.zeros_like(a);tmp[...,:272]=a[...,:272];tmp[...,272:]=guess.reshape(*a.shape[:-1],160)
    branches=np.concatenate([tr,tmp[:,:,None]],axis=2)
    dec=np.stack([decisions(z,x,y,b) for z in branches.reshape(-1,432)]).reshape(*branches.shape[:-1],-1)
    return dict(diag=dg,lag=c,predict=bo,dec=dec)
def report(obs):
    print('arm',edits)
    print('diag',np.round(obs['diag'].mean((0,1)),4))
    k=np.array(codes)
    for src,q in [('lag',obs['lag']),('infer',obs['predict'][:,:,:,0]),('half',obs['predict'][:,:,:,1]),
                  *[(f'choice{j}',obs['dec'][:,:,:,j,:5]) for j in range(4)]]:
        print(src,'on lower on higher peak own')
        for j,e in enumerate(edits):
            r=q[:,:,j]
            print(e,*np.round([r[:,np.arange(3),k+i].mean() for i in (-1,0,1)],4),np.mean(r.argmax(2)==k))
        for mode in [1,3,5]:
            y=q[:,:,mode]-q[:,:,mode+1]
            score=.5*(y[:,np.arange(3),k-1]-y[:,np.arange(3),k+1])
            print('direction response',mode,score.mean(),score.mean(0).round(3))
        if src in ('infer','half'):print('rmse',np.sqrt(np.mean((q-obs['lag'])**2)))
    print('accuracy',obs['dec'][...,-2].mean((0,1)))
if __name__=='__main__':
    tic=process_time()
    vals=[]
    for s in dev:
        path=rot/f'dev{s}.npz'
        if not path.exists():
            q=dev_rot(s)
            output(path,**q)
        print(s,process_time()-tic,flush=True)
        vals.append(dict(np.load(path)))
    report({k:np.stack([q[k] for q in vals]) for k in vals[0]})
