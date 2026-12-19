"""Independent literal CE and autograd on both radii, plus symmetry and replay."""
import argparse
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from scipy.special import gamma

from bridge import (SHAPES,BRANCH,MODELS,observed,forecast,batch,field,forward,unit,standard,
                    adjoints,backward,cubic,cubic_nodes,gram)
from bridge_run import AGES,gather,TMP


def physical(z,x,y,d,n,alpha):
    w=torch.tensor(z,requires_grad=True)
    a=w[:d]
    R=w[d:d+d*d].view(d,d)
    O=w[-d*n:].view(n,d)
    mu=np.sqrt(2.)*gamma((n+1)/2)/gamma(n/2)
    low=mu*alpha
    high=(n-low*mu)/(mu-low)
    p=(high-mu)/(high-low)
    X=torch.tensor(x)
    X=X/X.norm(dim=1,keepdim=True)*(X.square().mean().sqrt())
    Y=torch.tensor(y)
    loss=0
    for freq,radius in ((p,low),(1-p,high)):
        h=0
        for col in (radius*X).T:
            h=torch.relu(col[:,None]*a+(0 if isinstance(h,int) else h@R.T))
        loss+=float(freq)*cross_entropy(h@O.T,Y)
    return torch.autograd.grad(loss,w)[0].detach().numpy()


def single(z,s,d,n,age):
    rng=np.random.default_rng([s,d,n,age,1])
    x,y=batch(rng,n)
    q=unit(x)
    w=field.unpack(z[0],d,n)
    h,logits=forward(w,q)
    A,B=adjoints(logits)
    delta=backward(w,q,h,A-B)
    alt=[]
    selfcheck=[]
    for labels in (y,(y+1)%n):
        alphas=[1/16,.5]
        g,g2=[physical(z[0],x,labels,d,n,alpha) for alpha in alphas]
        alt.append(g-g2)
        if labels is y:
            params=[]
            for grad in (g,g2):
                par=torch.nn.Parameter(torch.tensor(z[0]))
                opt=torch.optim.AdamW([par],lr=.04/d**.5*min(1,age/16384)*max(.01,.01**(2*age/2**20)),
                                      weight_decay=.001)
                opt.state[par]={"step":torch.tensor(float(age)),"exp_avg":torch.tensor(z[1]),
                                "exp_avg_sq":torch.tensor(z[2])}
                par.grad=torch.tensor(grad)
                opt.step()
                params.append(par.detach().numpy())
    trials=observed(z,s,d,n,age,(1,))[0][0]
    selfcheck+=[abs(trials[1:3]-params).max(),abs(delta-alt[0]).max(),abs(alt[0]-alt[1]).max()]
    # Compare the mean-temperature divided difference with its third derivative.
    Z=torch.tensor(logits[:16])
    def phi(t):
        return t*torch.softmax(t*Z,1)
    def diff(fn):
        return lambda x: torch.func.jvp(fn,(x,),(torch.ones_like(x),))[1]
    d3,_,mid,_=cubic_nodes(n)
    ddd=diff(diff(diff(phi)))(torch.tensor(mid))
    selfcheck+=[abs(cubic(logits[:16],1)-d3/6*ddd.detach().numpy()).max()]
    return np.array(selfcheck)


def reorder(z,d,n):
    j=np.arange(d)[::-1]
    return np.stack([field.pack((a[j],R[j,:][:,j],O[:,j])) for a,R,O in (field.unpack(v,d,n) for v in z)])


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--folder",default="transfer")
    p.add_argument("--replay",action="store_true")
    opt=p.parse_args()
    folder=TMP/opt.folder
    for d,n in SHAPES:
        pre=gather(folder,"pre",d,n)
        post=gather(folder,"post",d,n) if opt.replay else None
        for j,age in enumerate(AGES):
            errors=np.max([single(z[j],s,d,n,age) for z,s in zip(pre["z"][:3],pre["seeds"][:3])],0)
            seed=pre["seeds"][0]
            z=pre["z"][0,j]
            print("age",age,"d n",d,n,"Adam first step, physical twin gradient, relabel, 3rd derivative",errors,flush=True)
            assert errors.max()<1e-10
            if opt.replay:
                obs=observed(z,seed,d,n,age)[0]
                err=abs(obs-post["obs"][0,j]).max()
                perm=observed(reorder(z,d,n),seed,d,n,age,stops=(16,))[0][0]
                change=abs(reorder(perm,d,n)-obs[2]).max()
                original=forecast(z,seed,d,n,age)
                diff=abs(original-pre["pred"][0,j]).max()
                print("repeat outcomes",err,"forecast",diff,"permutation +16",change)
                assert max(err,diff)<1e-11


if __name__=="__main__":
    main()
