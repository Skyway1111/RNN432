"""Independent derivative, optimizer, integration and stock-kernel checks."""
import subprocess
from scipy.integrate import quad
from experiments.tiny_sectors import sectors,measure
from study import *
from choices import geometry,compare


def get_old():
    for key,name in [('old','prefix'),('old_route','route')]:
        path=TMP/(key+'.npz')
        if not path.exists():
            path.write_bytes(subprocess.check_output(['git','show',f'75a225b:runs/6d6389626453377f/{name}.npz']))


def compare_geometry(w):
    values=geometry(w)[1]
    rows=list(sectors(tiny.unpack(w)))
    mass=np.zeros((2,3))
    signs=set()
    for q,s,y in rows:
        mass[y,s+1]+=q
        if s: signs.add(s)
    side=int(-1 in signs)-int(1 in signs) if signs else 2
    assert side==values[0]
    return np.max(abs(mass.ravel()-values[6:]))


def grad(w,data,j,alt):
    """Use independent leaves for the direct + self route and the cross route."""
    W=torch.tensor(w,requires_grad=True)
    x,y=torch.from_numpy(data)
    h=torch.relu(W[:,None,:2]*x[:,None])
    R=W[:,2:6].reshape(-1,2,2)
    f=torch.relu(h@R.transpose(1,2)+W[:,None,:2]*y[:,None])
    z=f@W[:,6:].reshape(-1,2,2).transpose(1,2)
    loss=torch.nn.functional.cross_entropy(z.reshape(-1,2),(y<x).long().repeat(len(w)),reduction='sum')/BATCH
    full=torch.autograd.grad(loss,W)[0].numpy()
    k=1-j
    own=torch.tensor(w[:,j,None],requires_grad=True)
    cross=own.detach().clone().requires_grad_()
    b=W[:,k,None].detach()
    hj=torch.relu(x*own);hh=torch.relu(x*cross);hk=torch.relu(x*b)
    R=R.detach()
    weak=torch.relu(own*y+R[:,j,j,None]*hj+R[:,j,k,None]*hk)
    strong=torch.relu(b*y+R[:,k,j,None]*hh+R[:,k,k,None]*hk)
    d=(W[:,8:]-W[:,6:8]).detach()
    q=(h==0).all(-1)
    weak0=d[:,j,None];other=d[:,k,None]
    logits=weak0*weak+other*strong
    shadow=torch.tensor(alt[:,None])
    label=(y<x).double()
    err=(logits.sigmoid()-label).detach()
    new=((shadow*weak+other*strong).sigmoid()-label).detach()
    def backward(pair,weight):
        grads=torch.autograd.grad(pair,(own,cross),grad_outputs=weight/BATCH,retain_graph=True,allow_unused=True)
        return [a.detach().numpy().ravel() if a is not None else np.zeros(len(w)) for a in grads]
    xq=backward(weak,q*err)[0];xa=backward(weak,err)[0]
    both=backward(logits,err)
    np.testing.assert_allclose(both[0]+both[1],full[:,j],atol=3e-13)
    vs=backward(shadow*weak+other*strong,new)
    pr=backward(logits,new)
    gq=backward(shadow*weak,q*new)[0]
    d0=d[:,j].numpy()
    return full,dict(Q=xq,X=xa-xq,A=xa,zero=both[1],alog=sum(vs),log=sum(pr),qlog=gq-d0*xq)


def expected(cfg,s,log,xy,j,p,t):
    w,m,v=s.transpose(1,0,2)
    d=w[:,8+j]-w[:,6+j];alt=log[:,0]
    g,g2=grad(w,xy,j,alt)
    adjusted=g.copy()
    for i,(_,mode,lo,hi,ctrl,swap,when,site,on,off) in enumerate(cfg):
        if mode and lo<=t<hi:
            name=ROUTES[mode]
            if name in ('a0','lit'): u=g2['zero'][i]-g[i,j]
            elif name in ('log','alog'): u=g2[name][i]-g[i,j]
            elif name=='qlog': u=g2['qlog'][i]
            else:
                f={'q0':0,'x0':0,'afix':log[i,2],'qfix':log[i,2],'qflip':-d[i]}.get(name,alt[i])
                u=(f-d[i])*g2[name[0].upper()][i]
            index=1-j if ctrl==1 else j
            adjusted[i,index]+=u
            if name in ('a0','lit') and index==j: adjusted[i,j]=g2['zero'][i]
        if site and on<=t<off:
            c=2+2*(1-j)+j
            if site==2: adjusted[i,2+3*j]-=g[i,c]
            else: adjusted[i,c]*={1:0.,3:4.,4:.25}[int(site)]
    eta=next_step(t)
    scale=1-.999**(t+1)
    vv=.999*log[:,1]+.001*g[:,8+j]**2
    da=(1-.001*eta)*alt-2*eta*(.9*m[:,8+j]+.1*g[:,8+j])/(np.sqrt(vv/scale)+1e-8)
    mm=.9*m+.1*adjusted
    vs=.999*v+.001*adjusted**2
    native_m=.9*m+.1*g
    native_v=.999*v+.001*g*g
    control=cfg[:,4]
    mask=(control==CONTROLS.index('m'))
    vs[mask]=native_v[mask]
    mask=(control==CONTROLS.index('v'))
    mm[mask]=native_m[mask]
    def calc(m,v): return -eta*(.001*w+m/(np.sqrt(v/scale)+1e-8))
    delta=calc(mm,vs)
    mask=(control==CONTROLS.index('len'))
    ref=calc(native_m,native_v)
    norm=lambda x:np.linalg.norm(x,axis=1,keepdims=True)
    delta[mask]=ref[mask]*(norm(delta)/norm(ref))[mask]
    mm[mask]=native_m[mask];vs[mask]=native_v[mask]
    nxt=w+delta
    for i,x in enumerate(cfg):
        swap,when=x[5:7]
        if not swap or log[i,7] or not (when==t+1 or (when<0 and t+1>=-when and p*nxt[i,j]<0)): continue
        if swap in (2,3):vs[i,[6+j,8+j]]=vv[i]
        diff=(da[i]-nxt[i,8+j]+nxt[i,6+j])/2
        if swap!=2:
            nxt[i,8+j]+=diff
            nxt[i,6+j]+=diff if swap==4 else -diff
    return np.stack([nxt,mm,vs],axis=1),np.column_stack([da,vv])


def audit_steps(item,evt=None):
    j,p=int(item['j']),int(item['p'])
    if evt is None:
        t=CUT
        arms={**BASE,'literal':arm(1,'lit')}
        cfg,s,log=setup(item,arms)
        # Exercise release swaps on this short panel rather than after 4096 updates.
        cfg[cfg[:,6]==5632,6]=CUT+6
        n=20
    else:
        t=int(evt['t'])
        names=event_arms(t,64,110)
        cfg=np.array([names[k] for k in GAINS+CROSS],np.int32)
        s=np.tile(evt['state'],(len(cfg),1,1))
        log=np.tile(evt['aux'],(len(cfg),1))
        n=260
    rg=rng(item['seed'],4)
    out=np.empty((1,len(s),10));peak=np.zeros(4)
    for h in range(n):
        xy=rg.standard_normal((2,BATCH))
        check=h<16 or h in (31,51,52,63,75,76,95,127,191,255,256,259)
        if check: ref,shadow=expected(cfg,s,log,xy,j,p,t+h)
        build()(tiny._kernel(),t+h,1,len(s),j,p,cfg,xy,s,log,out)
        if check:
            e=np.r_[np.max(abs(s-ref),axis=(0,2)),np.max(abs(log[:,:2]-shadow))]
            peak=np.maximum(peak,e)
    print('autograd actual-state step',item['seed'],t,n,len(s),'W m v shadow errors',peak)
    assert peak.max()<5e-10


def quadrature(w,j,p,mask):
    """Direct 2D product quadrature split at gate/target roots. Independent of the radial table."""
    a,R,O=tiny.unpack(w)
    d=O[1]-O[0]
    xg,hg=np.polynomial.legendre.leggauss(192)
    r=6*(1+xg);rw=hg*6*r*np.exp(-r*r/2)/(2*np.pi)
    g=np.zeros((2,10))
    for sign in (-1,1):
        c=R@np.maximum(0,sign*a)
        knots=sorted(set([-np.pi/2,sign*np.pi/4,*np.arctan(-c/a),np.pi/2]))
        for lo,hi in zip(knots,knots[1:]):
            theta=(xg+1)*(hi-lo)/2+lo
            x=sign*np.cos(theta);y=np.sin(theta)
            prev=np.maximum(0,x[:,None]*a)
            f=np.maximum(0,prev@R.T+y[:,None]*a)
            delta=r*(expit((f@d)[:,None]*r)-(y<x)[:,None])
            u=d*(f>0)
            ga=u*y[:,None]+(u@R)*(prev>0)*x[:,None]
            if mask:
                ga[:,j]=u[:,1-j]*R[1-j,j]*(prev[:,j]>0)*x
            gr=(u[:,:,None]*prev[:,None,:]).reshape(-1,4)
            deriv=np.column_stack([ga,gr,-f,f])
            for power in (1,2):
                g[power-1]+=((delta**power@rw)*hg*(hi-lo)/2)@(deriv**power)
    return g


def check_polar(item,evt):
    j,p=int(item['j']),int(item['p'])
    state=evt['state']
    before=canonical(state,j,p)
    errs=[]
    for mask in (False,True):
        raw=quadrature(state[0],j,p,mask)
        truth=canonical(np.vstack([state[0],raw]),j,p)
        step=before.copy()
        out=np.empty((1,8))
        kernel_polar()(1,int(evt['t']),int(mask),0,8,radius(),step,out)
        mean=10*(step[1]-.9*before[1])
        sq=1000*(step[2]-.999*before[2])
        raw2=(sq-mean**2)*BATCH+mean**2
        errs.append([abs(mean-truth[1]).max(),abs(raw2-truth[2]).max()])
    b,e=before[0,[5,7]]
    exact=quad(lambda y:-e/(2*np.pi)*np.exp(-.5*y*y)*expit(e*b*y),0,np.inf,epsabs=1e-14)[0]
    asym=np.log(2)/(2*np.pi*b)
    print('angular mean, raw second max errors',np.max(errs,axis=0),'strong multiplier actual/asymptotic',exact,asym)
    assert np.max(errs,axis=0)[0]<1e-3 and np.max(errs,axis=0)[1]<.2 and 0<exact<=asym


def stock_check(n=3):
    get_old()
    dev=list(seeds_dev(max(n,16)))
    build();kernel_polar()
    candidates=[dev[i] for i in [0,8,11]]
    for item in candidates[:n]:
        e=event(item)
        print('archived event',item['seed'],e['t'])
        audit_steps(item);audit_steps(item,e);check_polar(item,e)
        audit_seed=int(item['seed'])
        for branch in (0,1):
            init=tiny.initial(audit_seed)
            actual=prefix((audit_seed,init,branch,0))
            path=tiny.train(init,[audit_seed,0],CUT,[[CUT*branch]*2])[:,0]
            np.testing.assert_array_equal(path[-1],actual['state'][0])
            assert compare_geometry(path[-1])<1e-13
    z=load(TMP/'old_route.npz')
    assert max(compare_geometry(w) for w in z['w'].reshape(-1,10)[:256])<1e-13
    print('prefix U/D and 256 independent geometry checks pass')


if __name__=='__main__':
    stock_check()
