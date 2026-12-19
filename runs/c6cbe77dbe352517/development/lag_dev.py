"""Does the identical operator move the expected slots at other cuts?"""
import numpy as np
from pilot import zoo
from pair_dev import dual
from phase import K, Geometry, F, delta, forward, idx, permute_matrix, run_net, shift, polar
P=np.array([1,3,5,2,0,6,4])


def probe(w,b,x,cut):
    geo=Geometry(w,b)
    h=forward(w,x[:,:cut])
    c=run_net(w,x)
    two=dual(w,b,geo)
    out={}
    for which,u in [('one',geo.U),('two',two)]:
        res=[]
        for p in (P,np.argsort(P)):
            mat=permute_matrix(p)
            m=np.kron(np.eye(u.shape[1]//6),mat)
            q=geo.read(h)
            dx=delta(q,u,m)
            pred=idx(forward(w,x[:,cut:],geo.write(q+dx)) @ w[2].T)
            offs=cut-K
            absperm=np.r_[p,np.arange(7,10)]
            lagperm=np.r_[np.arange(offs),p+offs,np.arange(cut,10)]
            sub=(c>=offs)&(c<7)
            split=(lagperm[c]!=absperm[c])
            c1=run_net(w,x[:,np.argsort(lagperm)])
            c2=run_net(w,x[:,np.argsort(absperm)])
            mask=(c1!=c2)
            er=(c1!=np.argsort(-x[:,np.argsort(lagperm)],axis=1)[:,1])
            res.append([(pred==lagperm[c])[sub].mean(),(pred==absperm[c])[sub].mean(),(pred==c1)[mask].mean(),
                        (pred==c2)[mask].mean(),(pred==c1)[mask&er].mean(),(pred==c2)[mask&er].mean(),mask.mean(),
                        (pred==c1).mean(),(pred==c2).mean()])
        out[which]=np.mean(res,0)
    return out


if __name__=="__main__":
    rng=np.random.default_rng(1879005)
    np.set_printoptions(linewidth=200,precision=3,suppress=True)
    x=rng.normal(size=(8192,10))
    b=rng.normal(size=(32768,10))
    for t in [1024,4096,16384,2**20]:
        print('lagC absC lagNet absNet lagErr absErr diff lagAcc absAcc')
        for cut in [8,9,10]:
            stats=[probe(zoo(s,t),b,x,cut) for s in range(5)]
            for name in stats[0]:
                print(t,cut,name,np.mean([s[name] for s in stats],axis=0))
