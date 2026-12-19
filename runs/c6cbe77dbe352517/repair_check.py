"""Independent repair calculation, plus replication on the second ordinary cohort."""
import sys
from pathlib import Path

import numpy as np
from assay import Panel, archive
from features import Frame
from phase import unpack
from repair import evaluate
from verify import F, audit, ortho, t

ROOT=Path(__file__).resolve().parent


@t.no_grad()
def check(w,x,b,high,low):
    net=t.nn.RNN(1,16,bias=False,batch_first=True,nonlinearity="relu")
    net.weight_ih_l0.copy_(t.tensor(w[0])[:,None])
    net.weight_hh_l0.copy_(t.tensor(w[1]))
    O=t.tensor(w[2])
    def initial(z):
        return net(z[:,:7,None])[1][0]
    data=initial(b)
    mean=data.mean(0)
    cov=t.cov(data.T,correction=0)
    D=t.linalg.cholesky(cov+1e-6*cov.diagonal().diag())
    def white(h):
        return t.linalg.solve_triangular(D,(h-mean).T,upper=False).T
    features=white(data)
    M,N=[features.T@F[index] for index in b[:,:7].topk(2).indices.T]
    V=ortho(t.cat((M/M.norm(),N/N.norm()),1))
    q=white(initial(x))
    a,s=x[:,:7].topk(2).indices.T
    role=(q@V).reshape(len(x),6,2)
    goal=t.cat((F[a],F[s]),1).reshape(role.shape)
    theta=t.atan2(role[:,:,0]*goal[:,:,1]-role[:,:,1]*goal[:,:,0],(goal*role).sum(2))
    y=x.topk(2).indices[:,1]
    out={}
    def predict(z,tail):
        return (net(tail[:,:,None],z.unsqueeze(0))[1][0]@O.T).argmax(1)
    for key,f in (("right",.1),("away",-.1),("native",0.),("full",1.),("A",.1),("B",.1)):
        phi=f*theta
        if key=="A":
            phi[:,3:]=0
        if key=="B":
            phi[:,:3]=0
        e=phi.cos()-1
        o=phi.sin()
        J=t.stack((e,-o,o,e),2).reshape(len(x),6,2,2)
        move=t.einsum("nkij,nkj->nki",J,role).flatten(1)@V.T
        h=(q+move)@D.T+mean
        for kind,tail,truth in [("iid",x[:,7:],y),("H",high,a),("L",low,s)]:
            out[key+"/"+kind]=(predict(h,tail)==truth).sum().item()
    return out


def main(dev):
    n=8192
    panel=Panel(n,*((1879901,1879902,1879903) if dev else (1870300,1872210,1872220)))
    b=np.random.default_rng(1879900 if dev else 1871100).normal(size=(32768,10))
    local=[t.from_numpy(z) for z in [panel.x,b,panel.high,panel.low]]
    gen=t.Generator().manual_seed(1879960 if dev else 1876020)
    x=t.randn(n,10,generator=gen)
    cal=t.randn(32768,10,generator=gen)
    top=x[:,:7].topk(2).values
    m,s=t.special.ndtr(top).T
    hi=m[:,None]*t.rand(n,3,generator=gen)
    lo=s[:,None]*t.rand(n,3,generator=gen)
    hi[t.arange(n),t.randint(3,(n,),generator=gen)]=m+(1-m)*t.rand(n,generator=gen)
    low,high=t.special.ndtri(lo),t.special.ndtri(hi)
    donor=t.where(x[:,:7]<top[:,1,None],t.special.ndtri(s[:,None]*t.rand(n,7,generator=gen)),x[:,:7])
    models=range(1) if dev else range(80,112)
    if not dev:
        weights=np.load(ROOT/"repair.npz")
    totals,old={},{}
    for i in models:
        w=archive(0,16384) if dev else unpack(weights[str(1860000+i)][2].astype(float))
        direct=check(w,*local)
        g=Frame(w,b,(1879920 if dev else 1875900)+i)
        exact=evaluate(w,g,panel,np.random.SeedSequence((1879930 if dev else 1875800)+i,spawn_key=(0,)))
        for key,count in direct.items():
            assert exact[key][0]==count,(i,key,count,exact[key])
        for key,count in check(w,x,cal,high,low).items():
            totals[key]=totals.get(key,0)+count
        for key,v in audit(np.concatenate([v.ravel() for v in w]),(x,cal,donor,high,low)).items():
            old[key]=old.get(key,0)+v
    print("Verified repair by Torch RNN, Cholesky and explicit rotation matrices.",len(direct),"counts x",len(models))
    print("Independent repeat Torch",1879960 if dev else 1876020,"8192 trials per model, 32768 calibration")
    for key,count in totals.items():
        print("repairRepeat",key,f"{count/(len(models)*n):.6f}",count)
    for key,(num,den) in old.items():
        print("secondCohort",key,f"{num/den:.6f}",num,den)


if __name__=="__main__":
    main("--dev" in sys.argv)
