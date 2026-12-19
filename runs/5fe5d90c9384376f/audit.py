"""Independent law, gradient and optimizer checks and exact replays."""
from itertools import product
import sys
from sim import (np, B, rng, engine, radius, RATES, config, initial, amplitude,
                 trial, load, digest, supports, ROOT)
from study import jobs, STAGE


def law():
    # Exhaust the joint law on a fixed three-update native gradient tape.
    gen=rng(2139800,110)
    s=np.array([.7,.5,1.2])
    g=gen.standard_normal((3,6))*.4
    time=.001*.999**np.arange(2,-1,-1)
    for b in [1,2,3]:
        rows=[]
        for cross in [0,1]:
            samples=[]
            for choices in product([0,1],repeat=(len(s)+b-1)//b):
                for signs in product([-1,1],repeat=2*len(s)):
                    a=np.zeros_like(g)
                    for t,x in enumerate(s):
                        i=choices[t//b]
                        j=i^cross
                        a[t,i]=x*signs[t*2]
                        a[t,2+j]=-x*signs[t*2+1]/np.sqrt(2)
                        a[t,4+j]=-a[t,2+j]
                    samples.append(g+a)
            rows.append(np.stack(samples))
        same,diff=rows
        for part in [slice(None,2),slice(2,None)]:
            seq=lambda x: sorted(map(tuple,x[:,:,part].reshape(len(x),-1)))
            assert seq(same)==seq(diff)
        errors=[]
        for power in [1,2,3]:
            def raw(v):
                a=v.reshape(len(v),-1)
                return np.einsum('n'+',n'.join('ijk'[:power])+'->'+'ijk'[:power],*[a]*power,optimize=True)/len(a)
            errors.append(abs(raw(same)-raw(diff)).max())
        v=lambda x: np.cov((time@np.square(x)).T,bias=True)
        cov=v(same)-v(diff)
        expected=np.zeros((6,6))
        sums=np.bincount(np.arange(len(s))//b,weights=time*s*s)
        expected[:2,2:]=np.array([[1,-1,1,-1],[-1,1,-1,1]])*(sums@sums)/4
        expected[2:,:2]=expected[:2,2:].T
        print('held per',b,'raw errors through 3',errors,'Δv0,v4',cov[0,4],expected[0,4],
              'max cov error',abs(cov-expected).max())
        assert max(errors)<1.e-12 and abs(cov-expected).max()<1.e-18


def gradient():
    lib=engine()
    x=np.ascontiguousarray(np.r_[np.linspace(-708.,0.,65536),np.linspace(-11000.,-708.,65536)])
    z=np.zeros_like(x)
    lib.exp_test(len(x),x,z)
    error=abs(np.exp(x)-z)/np.maximum(np.exp(x),np.finfo(float).tiny)
    print('exp vs NumPy, relative with normal floor',error.max())
    assert error.max()<1.e-14
    gen=rng(2139800,111)
    w=initial(np.arange(2139800,2139864))
    peak=0.
    for mult in [1.,4.,16.,40.]:
        x=gen.normal(size=(len(w),2,B))
        out=np.empty((len(w),2,10))
        lib.compare(len(w),x,w*mult,out)
        error=abs(out[:,0]-out[:,1])
        peak=max(peak,float((error/(1+abs(out[:,1]))).max()))
        print('fast vs az.tiny grad: scale, max abs',mult,error.max())
    print('peak scaled',peak)
    assert peak<1.e-11
    # Independent polar check on 8 initializations, Gaussian iid.
    a=np.zeros((8,2,10))
    lib.population(len(a),w,radius(),a)
    errors=[]
    for h in range(8):
        x,y=gen.standard_normal((2,131072))
        weight=w[h]
        i,r,d=weight[:2],weight[2:6].reshape(2,2),weight[8:]-weight[6:8]
        p=np.maximum(x[:,None]*i,0)
        q=np.maximum(p@r.T+y[:,None]*i,0)
        e=(1/(1+np.exp(-q@d))-(y<x))[:,None]
        u=e*d*(q>0)
        inputs=u*y[:,None]+((u@r)*(p>0))*x[:,None]
        row=np.column_stack([inputs,(u[:,:,None]*p[:,None,:]).reshape(len(x),4),-q*e,q*e])
        errors.append([row.mean(0)-a[h,0],np.mean(row*row,axis=0)-a[h,1]])
    print('polar vs iid 8x131072 mean and row-square MAE, max abs',
          np.mean(abs(np.array(errors)),axis=(0,2)),np.max(abs(np.array(errors)),axis=(0,2)))


def torch_update():
    import torch
    from az import zoo
    torch.set_num_threads(1)
    seed=2139866
    n=128
    data=rng(seed,60).standard_normal((n,2,B))
    sign=rng(seed,61).choice([-1.,1.],(n,2))
    bits=rng(seed,62).integers(0,2,n,dtype=np.int32)
    w=initial([seed])[0]
    scale,donor=amplitude(w,n,0,data)
    names=['N','V','L','N::1','native']
    cfg,dose=config(scale,names)
    arms=len(cfg)
    state=np.zeros((arms,3,10))
    state[:,0]=w
    path=np.empty((n,arms,10))
    engine().run(0,n,arms,n,0,0,radius(),RATES,data,cfg,dose,sign,bits,state,
                 np.zeros((arms,3,4),np.int32),np.zeros((arms,56)),path)
    np.testing.assert_array_equal(state[-1],donor)
    def grad(net,x):
        net.zero_grad(set_to_none=True)
        _,h=net[0](x[...,None])
        torch.nn.functional.cross_entropy(net[1](h[0]),x.argmin(1)).backward()
        return torch.nn.utils.parameters_to_vector([p.grad for p in net.parameters()]).detach().numpy()
    errors=[]
    targets=[]
    # Check both the exogenous dose tape and AdamW against actual Torch autograd.
    for arm in [16,0,1,7,10,12]:
        net,opt,schedule=zoo.training(zoo.initialize(seed,(2,2)).double())
        trace=[]
        for t,xy in enumerate(data):
            x=torch.from_numpy(xy.T)
            if arm==16:
                u=grad(net,x[:B//2])
                v=grad(net,x[B//2:])
            g=grad(net,x)
            if arm==16:
                targets.append(np.r_[np.linalg.norm(g),np.linalg.norm(u-v)/2]/np.sqrt(2))
            else:
                a,b=divmod(arm%4,2)
                if arm==12:
                    a^=bits[t]
                    b^=bits[t]
                s=targets[t][int(arm==7)]
                if arm==10: s=min(*abs(g[:2]),*(np.sqrt(2)*abs(g[8:])))
                g[a]+=s*sign[t,0]
                g[8+b]+=s*sign[t,1]/np.sqrt(2)
                g[6+b]-=s*sign[t,1]/np.sqrt(2)
                torch.nn.utils.vector_to_parameters(torch.from_numpy(g),[p.grad for p in net.parameters()])
            opt.step()
            schedule.step()
            trace.append(zoo.flat(net))
        final=zoo.snapshot((net,opt,schedule))
        errors.append([np.max(abs(path[:,arm]-trace)),*np.max(abs(final-state[arm]),axis=1)])
    print('Torch autograd AdamW 128 steps native,N00,N01,V11,L10,redraw00 peak path/w/m/v',np.max(errors,axis=0))
    print('Torch donor N,V max',np.max(abs(scale[:,:2]-targets),axis=0))
    assert np.max(errors)<2.e-11 and np.max(abs(scale[:,:2]-targets))<1.e-12


def replay(name):
    z=load(name)
    group,kind=name[-1],name[:-1]
    methods,settings=jobs(group,kind)
    ids=[0,len(z['seed'])//2,len(z['seed'])-1] if kind in ['train','pred'] else [0]
    w=initial(z['seed'][ids])
    for i,start in zip(ids,w):
        fresh=trial((z['seed'][i],start),methods,**settings)
        for k in z:
            np.testing.assert_array_equal(fresh[k],z[k][i],err_msg=f'{name} {i} {k}')
    print('bitwise',name,z['seed'][ids],digest(z))


if __name__=='__main__':
    if len(sys.argv)==1:
        law()
        gradient()
        torch_update()
    else:
        for tag in sys.argv[1:]: replay(tag)
