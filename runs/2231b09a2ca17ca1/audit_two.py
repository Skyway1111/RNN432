"""Independent FP64 autograd paths and direct angular sectors, outside the training kernel."""
import sys
from time import process_time
import torch as th
from spec import *
from az import zoo

th.set_num_threads(1)
th.set_num_interop_threads(1)


def exact(weights):
    # Partition each half circle by both gate roots, true crossing and both-on logit crossing.
    a=weights[:,:2]
    d=weights[:,8:]-weights[:,6:8]
    r=weights[:,2:6].reshape(-1,2,2)
    rows=[]
    for sign in (1,-1):
        prev=np.maximum(0,a*sign)
        intercept=(r@prev[:,:,None])[:,:,0]
        zero=-(intercept*d).sum(1)/(a*d).sum(1)
        bounds=np.broadcast_to([-np.pi/2,sign*np.pi/4,np.pi/2],(len(weights),3))
        angles=np.sort(np.column_stack([bounds,np.arctan(-intercept/a),np.arctan(zero)]),axis=1)
        center=np.tan((angles[:,1:]+angles[:,:-1])*.5)
        hidden=np.maximum(0.,intercept[:,None]+a[:,None]*center[:,:,None])
        z=hidden@weights[:,6:].reshape(-1,2,2).swapaxes(1,2)
        bad=(z.argmax(2)!=(center<sign))
        rows.append((np.diff(angles)*bad).sum(1)/(2*np.pi))
    return np.column_stack(rows)


def reference(z,n,seed,policies,path=None):
    rng=np.random.default_rng([int(seed),1])
    w,m,v=(th.tensor(a[None].repeat(len(policies),0)) for a in z)
    first=[s[0] for s in policies]
    second=[s.rstrip('-+')[-1] for s in policies]
    scale=th.tensor([.5 if s.endswith('-') else 1.5 if s.endswith('+') else 1. for s in policies],
                    dtype=th.float64)[:,None]
    paths,stops=[],[]
    for i in range(n):
        if path is not None and i:
            w=th.tensor(path[i-1])
        t=8192+i
        src=th.tensor(rng.standard_normal((2,1024))).T
        x=src[:512]
        pos=(x.sum(1)>0)[:,None]
        flip=x.flip(1)
        batches=dict(N=src,D=th.cat([x,x]),A=th.cat([x,flip]),
                     P=th.cat([x,th.where(pos,flip,x)]),Q=th.cat([x,th.where(pos,x,flip)]))
        draw=th.stack([batches[c] for c in first+second])
        weights=th.cat([w,w]).requires_grad_()
        a=weights[:,None,:2]
        h=th.relu(a*draw[:,:,:1])
        h=th.relu(a*draw[:,:,1:]+th.bmm(h,weights[:,2:6].view(-1,2,2).transpose(1,2)))
        y=th.bmm(h,weights[:,6:].view(-1,2,2).transpose(1,2))
        loss=th.nn.functional.cross_entropy(y.flatten(0,1),draw.argmin(2).ravel(),reduction='sum')/1024
        gm,gv=th.autograd.grad(loss,weights)[0].chunk(2)
        lr=.04/np.sqrt(2)*min(1,t/16384)*max(.01,.01**(2*t/1048576))*scale
        m=.9*m+.1*gm
        v=.999*v+.001*gv.square()
        w=w-lr*(.001*w+m/(1-.9**(t+1))/(th.sqrt(v/(1-.999**(t+1)))+1.e-8))
        if i+1 in (64,256,1024,2048,4096):stops.append(th.stack([w,m,v],1).numpy())
        if i>=n//2:paths.append(w.numpy())
    history=np.stack(paths)
    err=exact(history.reshape(-1,10)).reshape(len(history),len(policies),2).mean(0)
    return np.stack(stops,1),err


if __name__=='__main__':
    d=load(ROOT/'tiny_start.npz')
    z=load(ROOT/'tiny_post.npz')
    f=load(ROOT/'tiny_pred.npz')
    assert np.array_equal(z['seed'],d['seeds'][d['keep']])
    from twice import fork
    length=int(sys.argv[1])
    for k in (0,):
        seed=z['seed'][k]
        initial=d['start'][d['keep']][k]
        a,b=reference(initial,length,seed,list(f['rules']))
        i=list(f['steps']).index(length)
        delta=abs(a-z['st'][k,:,:i+1])
        err=abs(b-z['error'][k,:,i])
        print('independent FP64 autograd',seed,length,'max W m v by horizon',delta.max((0,3)),
              'direct angular error discrepancy',err.max(),'CPU',process_time())
        for arm,wd,rd in zip(f['rules'],delta,err):
            print('unbroken',arm,'max abs W at last',wd[-1,0].max(),'total risk discrepancy bound',rd.sum())
        path,check = fork(initial,[int(seed),1],length)
        np.testing.assert_array_equal(check,z['st'][k,:,:i+1])
        exactrisk=exact(path[length//2:].reshape(-1,10)).reshape(length//2,len(f['rules']),2).mean(0)
        np.testing.assert_allclose(exactrisk,z['error'][k,:,i],rtol=0.,atol=1.e-14)
        s,e=reference(initial,length,seed,list(f['rules']),path)
        shadow=abs(s-check)
        print('Same W at each step, independently accumulated m,v. max W,m,v by horizon',shadow.max((0,3)),
              'angular discrepancy',abs(e-exactrisk).max(),'CPU',process_time())
        assert shadow.max()<1.e-10 and abs(e-exactrisk).max()<1.e-12
        assert delta[:,:min(i+1,3)].max()<1.e-8
