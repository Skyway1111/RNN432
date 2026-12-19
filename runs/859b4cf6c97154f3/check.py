"""Independent autograd with a separate final R and true projected labels."""
from time import process_time
import numpy as np
import torch
from scipy.special import ndtr
from model import RNG, P, matrices, init, advance, batches, prefix, candidates, gate

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def target(x, kind):
    # Average e_Y over the full permissible final-token interval for each example.
    b = len(x)
    ab = x[:,:9].argsort(dim=1,stable=True)[:,[-1,-2]]
    s,m = x[:,:9].gather(1,ab).flip(1).T
    v = x[:,9]
    y = torch.eye(10,dtype=x.dtype)[x.argsort(dim=1,stable=True)[:,-2]]
    if kind=="U":
        idx = v>=s
        y[idx]=0
        y[idx,ab[idx,0]]=torch.special.ndtr(-m[idx])/torch.special.ndtr(-s[idx])
    elif kind=="D":
        idx = v<m
        y[idx]=0
        y[idx,ab[idx,1]]=torch.special.ndtr(s[idx])/torch.special.ndtr(m[idx])
    else:
        return y
    y[idx,9]=1-y[idx].sum(1)
    return y


def stock(s,t,q,j,dtype=torch.float64):
    w=torch.tensor(s[0],dtype=dtype,requires_grad=True)
    a,r,o=matrices(w)
    rf=r.detach().clone().requires_grad_()
    x=torch.tensor(q.T,dtype=dtype)
    h=torch.zeros(len(x),16,dtype=dtype)
    for u in x[:,:-1].T:
        h=torch.relu(h@r.T+u[:,None]*a)
    z=torch.relu(h@rf.T+x[:,9,None]*a)@o.T
    p=torch.log_softmax(z,dim=1)
    ref={}
    for k in ["N","U","D"]:
        loss=-(target(x,k)*p).sum()/len(x)
        g,gr=torch.autograd.grad(loss,(w,rf),retain_graph=True)
        if k=="N":
            g[16:272]+=gr.ravel()
            normal=gr
            base=g
        ref[k]=base.clone()
        matrices(ref[k])[1][j]+=gr[j]-normal[j]
    opt=torch.optim.AdamW([w],lr=.01*min(t/16384,1)*max(.01,.01**(2*t/1048576)),weight_decay=.001)
    expected=[]
    for k in ["N","U","D"]:
        with torch.no_grad():
            w.copy_(torch.tensor(s[0]))
        opt.state[w]={"step":torch.tensor(float(t)),"exp_avg":torch.tensor(s[1],dtype=dtype),
                      "exp_avg_sq":torch.tensor(s[2],dtype=dtype)}
        w.grad=ref[k]
        opt.step()
        expected.append(torch.stack([ref[k],w.detach(),opt.state[w]["exp_avg"],opt.state[w]["exp_avg_sq"]]).numpy())
    return np.stack(expected)


def check_step(s,t,q,j):
    g=stock(s,t,q,j)
    active=[]
    for k in range(3):
        w=s.copy()
        r=advance(w,t,q[None],k,j,details=True)
        active.append(np.vstack([r[0,:P],w]))
    active=np.stack(active)
    dif=np.abs(g-active)
    print("step", t, j,"max abs g,W,m,v",dif.max((0,2)),"max grad",abs(g[:,0]).max())
    np.testing.assert_allclose(g[:,0],active[:,0],rtol=2e-4,atol=2e-5)
    np.testing.assert_allclose(g[:,1:],active[:,1:],rtol=2e-5,atol=2e-6)


def pilot():
    seed=2360000
    rng=RNG(2360010)
    check_step(init(seed),0,batches(rng,1)[0],0)
    panel=RNG(2360020).normal(size=(1024,10))
    timer=process_time()
    s=prefix(seed,2360030)
    print("prefix s",process_time()-timer)
    print("errors",candidates(s[0],panel))
    j=candidates(s[0],panel).argmin()
    q=batches(rng,1)[0]
    check_step(s,8192,q,j)
    check_step(s,8192,q,s[0,:16].argmin())
    print("gate", gate(s[0],panel,j))
    for mode in (0,1,2,15,16):
        z=s.copy()
        q=batches(RNG(2360040),256)
        timer=process_time()
        tr=advance(z,8192,q,mode,j,details=False)
        elapsed=process_time()-timer
        print(mode,round(1e6*elapsed/256),gate(z[0],panel,j).round(6))




def integrate(w,x,j):
    """Exact constant-integrand intervals in the CDF, independent of contrast formula."""
    from model import hidden
    from pressure import row_inputs
    a,r,o=matrices(w)
    z=hidden(w,x)[0][9]
    b,c=x[:,:9].argsort(1,kind="stable")[:,[-2,-1]].T
    row=np.arange(len(x))
    l,p=ndtr(x[row,b]),ndtr(x[row,c])
    t=ndtr(-(z@r[j])/a[j])
    knots=np.sort(np.column_stack([l,p,t,np.zeros(len(x)),np.ones(len(x))]),axis=1)
    mid=.5*(knots[:,:-1]+knots[:,1:])
    low=mid<l[:,None]
    hi=mid>p[:,None]
    central=~(low|hi)
    mass=np.diff(knots)*((mid-t[:,None])*a[j]>0)
    last=o[9,j]
    left=o[b,j]
    right=o[c,j]
    observed=np.where(low,left[:,None],np.where(hi,right[:,None],last))
    upper=np.where(low,left[:,None],(((p-l)*last+(1-p)*right)/(1-l))[:,None])
    lower=np.where(hi,right[:,None],((l*left+(p-l)*last)/p)[:,None])
    coeff=((observed-np.stack([upper,lower]))*mass).sum(2)
    ref=row_inputs(w,x,j)[4]
    np.testing.assert_allclose(coeff,ref,atol=1e-12)
    return coeff@z/len(x),np.max(abs(coeff-ref))


def validate():
    from model import CACHE,NAMES
    from design import forecasts
    case=forecasts(0,True)
    q=batches(RNG(2361300),2)
    for j in case["which8192"][:2]:
        s=case["s"][1]
        check_step(s,8192,q[0],j)
        x=q[0].T.astype(float)
        w=s[0].astype(float)
        exact,quadrature=integrate(w,x,j)
        base=advance(s.copy(),8192,q[:1],0,j,details=True)[0]
        r=base[P:].reshape(8,16)
        np.testing.assert_allclose(r[5:7],exact,rtol=2e-5,atol=2e-7)
        mask=np.empty((1,64),dtype=np.uint16)
        advance(s.copy(),8192,q[1:],0,j,details=True,mask=mask)
        supplied=np.array([.81],dtype=np.float32)
        a,r,o=matrices(w)
        from model import hidden
        h,_=hidden(w,x)
        f,_=hidden(w,q[1].T.astype(float))
        assert np.array_equal(np.unpackbits(mask.view(np.uint8),bitorder="little").reshape(-1),f[10,:,j]>0)
        errors=[]
        for k,name in enumerate(NAMES):
            z=s.copy()
            m=(k+1)//2
            ans=advance(z,8192,q[:1],k,j,mask=None if not k else mask,details=True,dose=supplied)[0]
            if not k: continue
            idx=0 if k%2 else 1
            y=(target(torch.tensor(x),"N")-target(torch.tensor(x),"UD"[idx])).numpy()
            active=(f if m in (5,6) else h)[10,:,j]>0
            y*=active[:,None]
            lab=y@o[:,j]
            v=o[:9,j].mean()-o[9,j]
            sign=np.sign(v*a[j])*(-1 if idx else 1)
            z9=h[9]/len(x)
            raw=lab@z9
            binary=(-y[:,9]*v)@z9
            mean=z9[(h[10,:,j]>0) if m in (4,7,12,13) else np.ones(len(x),bool)].sum(0)
            def unit(vec):
                return vec/np.linalg.norm(vec)
            norm=np.linalg.norm(raw)
            rule={1:raw, 2:raw-binary, 3:raw-norm*unit(binary), 4:raw-sign*norm*unit(mean),
                  5:raw, 6:supplied[0]*unit(raw),7:sign*supplied[0]*unit(mean),8:exact[idx],
                  9:raw-sign*norm*np.eye(16)[j],10:-sign*supplied[0]*unit(mean),
                  11:raw-exact[idx],12:supplied[0]*unit(mean),
                  13:sign*np.linalg.norm(exact[idx])*unit(mean)}[m]
            err=np.linalg.norm(ans[-16:]-rule)/max(1,norm)
            errors.append(err)
            assert err<1e-5,(name,err)
            g=base[:P].copy()
            matrices(g)[1][j]+=ans[-16:]
            np.testing.assert_array_equal(ans[:P],g)
        print("receiver",j,"quadrature max",quadrature,"all control relative max",max(errors))

if __name__=="__main__":
    import sys
    if "pilot" in sys.argv:
        pilot()
    validate()
