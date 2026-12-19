"""Verify angular ranking and the actual step with physically rescaled examples."""
import argparse
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from scipy.special import gamma
from scipy.stats import binomtest

from steer import D,N,T,ARMS,field,TMP,gather,after,signal,select


def losses(w,ray,y):
    a=w[:D]
    R=w[D:D+D*D].reshape(D,D)
    out=w[-D*N:].reshape(N,D)
    mu=np.sqrt(2)*gamma((N+1)/2)/gamma(N/2)
    result=[]
    for alpha in [1/16,.5]:
        lo=alpha*mu
        hi=(N-mu*lo)/(mu-lo)
        p=(hi-mu)/(hi-lo)
        loss=0.
        for weight,radius in [(p,lo),(1-p,hi)]:
            h=w.new_zeros((len(ray),D))
            for t in (radius*ray).T:
                h=(t[:,None]*a+h@R.T).relu()
            loss=loss+weight*cross_entropy(h@out.T,y,reduction="none")
        result.append(loss)
    return result


def one(s,z,edge,directions,target):
    x=torch.tensor(np.random.default_rng([s,D,N,T,15]).standard_normal((1024,N)))
    y=x.argsort(1)[:,-2]
    rays=x/x.norm(dim=1,keepdim=True)
    w=torch.tensor(z[0],requires_grad=True)
    def contrast(weights):
        first,last=losses(weights,rays,y)
        return first-last
    q=np.stack([torch.autograd.functional.jvp(contrast,w,torch.tensor(v))[1].numpy()
                for v in directions])
    _,scores=signal(field.unpack(z[0],D,N),rays.numpy()*np.sqrt(N),directions)
    err=abs(scores-q).max()
    ranked=select(scores)
    top=np.argsort(-q,kind="stable",axis=1)[:,:512]
    mismatch=np.count_nonzero(np.take_along_axis(ranked[:3],top,1)<0)
    A,B=losses(w,rays*x.square().mean().sqrt(),y)
    mid=torch.autograd.grad(((A+B)/2).mean(),w,retain_graph=True)[0]
    rows=[]
    for i,(selector,subset) in enumerate(ARMS):
        shift=torch.autograd.grad(((A-B)*torch.tensor(ranked[selector])/2).mean(),w,
                                  retain_graph=True)[0]
        if subset=="other": shift[edge]=0
        if subset=="one":
            only=torch.zeros_like(shift)
            only[edge]=shift[edge]
            shift=only
        rows.extend([mid+shift,mid-shift])
    param=torch.nn.Parameter(w.detach().repeat(len(rows),1))
    lr=.04/D**.5*min(1,T/16384)*max(.01,.01**(2*T/2**20))
    opt=torch.optim.AdamW([param],lr=lr,weight_decay=.001)
    opt.state[param]={"step":torch.tensor(float(T)),"exp_avg":torch.tensor(z[1]).repeat(len(rows),1),
                      "exp_avg_sq":torch.tensor(z[2]).repeat(len(rows),1)}
    param.grad=torch.stack(rows)
    opt.step()
    diff=abs(param.detach().numpy().reshape(target[0].shape)-target[0]).max()
    print("seed",s,"max score error, boundary mask disagreements, stock W",err,mismatch,diff)
    assert err<1e-10 and diff<1e-10


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--folder",default="transfer")
    args=p.parse_args()
    folder=TMP/args.folder
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pre=np.load(folder/"steer_pre.npz")
    post=np.load(folder/"steer_post.npz")
    original=gather(folder,"pre",D,N)
    assert np.array_equal(original["seeds"],pre["seeds"]) and np.array_equal(pre["seeds"],post["seeds"])
    edges=pre["edges"]
    n=len(edges)
    ix=np.arange(n)
    P=pre["pred"][ix,:,edges]
    true=post["w"][ix,-1,:,0,edges]-post["w"][ix,-1,:,1,edges]
    ties=pre["checks"][:,2]
    print("roots with immediate score median ties",(ties>0).sum(),"max fraction",ties.max())
    print("Exact binomial pointwise limits assuming independent starts")
    for key,u in (("future",true[:,0]>0),("beats immediate",true[:,0]>true[:,1]),
                  ("sham",true[:,2]>0),("other routes",true[:,4]>0),("direct only",true[:,5]>0),
                  ("immediate elsewhere",true[:,6]<0)):
        print(key,u.sum(),n,binomtest(int(u.sum()),n).proportion_ci())
    print("distinct targets",len(set(edges)),"min target signal",true[:,0].min())
    # Include the largest error, largest tied group and both ends of the response.
    extra=(abs(P[:,0]-true[:,0]).argmax(),ties.argmax(),true[:,0].argmax(),
           true[:,0].argmin(),abs(true[:,2]).argmax(),abs(P[:,4]-true[:,4]).argmax())
    for i in sorted(set(range(min(n,3))).union(extra)):
        s=pre["seeds"][i]
        z=original["z"][i,1]
        edge=pre["edges"][i]
        d=pre["directions"][i]
        target=post["w"][i]
        one(s,z,edge,d,target)
        if i==0:
            repeat=abs(after(z,s,edge,d)[0]-target).max()
            print("reacquired all arms through +64, max W discrepancy",repeat)
            assert repeat<1e-12


if __name__=="__main__":
    main()
