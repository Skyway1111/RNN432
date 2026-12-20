"""Counterfactual input laws for attribution only. Each output is measured by fresh Monte Carlo."""
from complete import *
import itertools


def gaps(v,params):
    ans=np.empty_like(v)
    for j,bins in enumerate(params.reshape(3,4,4)):
        edge=np.r_[0,np.cumsum(bins[:,3])]
        a=np.minimum(3,np.searchsorted(edge[1:],v[:,j]))
        l,h,shift,p=bins[a].T
        frac=(v[:,j]-edge[a])/p
        y=(1-frac)*ndtr(-l-shift)+frac*ndtr(-h-shift)
        ans[:,j]=-ndtri(y)-shift
    assert (ans>=0).all()
    return ans


def batch(w,gen,n):
    from az import panel
    perm=np.argsort(gen.random((n,10)))
    weights=rule(4,7,4)[1]
    which=np.minimum(3,np.searchsorted(np.cumsum(weights),gen.random(n)))
    u=ndtri(rule(4,7,4)[0][which])
    q=ndtr(-u)
    x=np.zeros((n,10))
    row=np.arange(n)
    x[row,perm[:,3]]=u
    x[row[:,None],perm[:,4:]]=ndtri(gen.random((n,6))*ndtr(u)[:,None])
    def measure(top):
        x[row[:,None],perm[:,:3]]=top
        y,t=panel.choices(w,x)
        return (y==t).sum()
    # First rank in each successive iid triple determines a spacing with the true marginal law.
    z=np.sort(-ndtri(gen.random((n,3,3))*q[:,None,None]),axis=2)
    actual=measure(z[:,0])
    d=np.column_stack([z[:,0,0]-u,z[:,1,1]-z[:,1,0],z[:,2,2]-z[:,2,1]])
    indep=measure(u[:,None]+np.cumsum(d,1))
    for i,(_,_,_,params) in enumerate(gap_inputs(4)):
        pick=which==i
        d[pick]=gaps(gen.random((pick.sum(),3)),params)
    proxy=measure(u[:,None]+np.cumsum(d,1))
    # Leave fourth and all six lower values untouched. Change the upper pair only to product-rule nodes.
    ix=perm[:,:3]
    latest=ix.max(1)
    a,b=ix[ix!=latest[:,None]].reshape(-1,2).T
    def choose(r):
        nodes,m=rule(4,r,1)
        return nodes[np.minimum(3,np.searchsorted(np.cumsum(m),gen.random(n)))]
    r,t=choose(2),choose(1)
    x[row,a]=-ndtri(q*r*t)
    x[row,b]=-ndtri(q*r)
    x[row,latest]=-ndtri(q*gen.random(n))
    y,target=panel.choices(w,x)
    return np.array([actual,indep,proxy,(y==target).sum()])


def run(check=False):
    g=rng(5400096)
    if check:
        y=batch(read_model(0),g,65536)
        print("measurement preflight",y)
        return
    stored=CACHE/"whole.npz"
    whole=np.load(stored)
    pred=whole["est"].reshape(-1,5)
    ref=whole["hits"].reshape(-1,2).sum(1)/N
    total=2**19
    raw=[]
    for i,(b,j,s,w) in enumerate(copies()):
        halves=[]
        for h in (0,1):
            gen=rng(5409800+b,j,s,h)
            halves.append(np.sum([batch(w,gen,16384) for _ in range(total//32768)],axis=0))
        raw.append(halves)
    raw=np.array(raw)
    z=raw.sum(1)/total
    np.savez(CACHE/"oracles.npz",hits=raw)
    a=np.column_stack([ref,z[:,:3],pred[:,0],z[:,3],pred[:,3]]).reshape(6,2,2,-1)
    print("Whole-model error attribution. Exploratory. 24 copies matching the first whole-model panel.")
    print("PCG64 5409800+b,j,s,half. 2^19 paired forced laws each. Same U nodes, low values and positions.")
    print("Columns natural truth, U nodes only, independent exact marginal gaps, tilted bins, analytic gap projection, product4 nodes with real recurrence, analytic product4.")
    for s,sigma in enumerate(SCALES):
        v=a[:,:,s,:].mean((0,1))
        print(sigma,v)
        print("gap increments",np.diff(v[:5]),"product increments",np.diff(v[[0,1,5,6]]))
        rm=np.sqrt(((a[:,:,s,:]-a[:,:,s,0:1])**2).mean((0,1)))
        print("raw RMS errors including measurement uncertainty",rm)
    print("max binomial reference SE at most",.5/np.sqrt(total),"per forced law and copy.")


if __name__=="__main__":
    run(sys.argv[1]=="oraclecheck")
