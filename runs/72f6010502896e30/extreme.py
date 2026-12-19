"""Post-selected worst conditional line in each group, independently replayed."""
from scipy.special import ndtr,ndtri
from rate import inputs
from observe import repeat
from sweep import sweep
from study import *
from report import write
from audit import transform
import closure
import sys

def test(g,dev=False):
    n=1<<16
    grid=closure.geometry(8)
    w,a=inputs(g,dev)
    stats=load(OUT/f'cond{g}.npz')['rank'][:,0]
    i=int(np.argmax(stats[:,4]))
    v=w[i]
    z=v.astype('f')
    estimate,c,raw=closure.solve(v,grid,int(CAPS[8]),True)
    k=c[1]
    x=grid[:k,:10].astype(float)
    ids=grid[:k,10:13].astype(np.int32)
    exact=sweep(unpack(v),x,ids,4.5)[:,:3]
    weights=grid[:k,15:18].astype(float)
    prob=grid[:k,18:21].astype(float)
    M=(prob*weights).sum(1)
    diff=((raw[:k]-exact)*weights).sum(1)/M
    j=int(np.argmax(abs(diff)))
    np.testing.assert_allclose(abs(diff[j]),stats[i,4],rtol=0,atol=1.e-12)
    q=ids[j]
    node=grid[j:j+1]
    weight=weights[j]/M[j]
    mu=exact[j]@weight
    rounded=sweep(unpack(z.astype(float)),x[j:j+1],ids[j:j+1],4.5)[0,:3]@weight
    y=closure.solve(v,node,closure.FULL)[0]
    np.testing.assert_allclose(y-mu,diff[j],rtol=0,atol=2.e-7)
    roots=2400600 if dev else 2418500
    stream=rng(roots,g)
    boundaries=ndtr(-np.r_[x[j,q[[2,1,0]]],4.5])
    bank=np.repeat(x[j,:,None],n,axis=1)
    direct=np.zeros(2)
    for h in range(3):
        r=(np.arange(n)+stream.random(n))/n
        bank[q[2]]=-ndtri(boundaries[h]+r*(boundaries[h+1]-boundaries[h]))
        inp=bank.astype('f')
        hits=np.empty(n,np.int32)
        repeat(n,v.ctypes.data,bank.ctypes.data,hits.ctypes.data)
        count=speed(z.ctypes.data,inp.ctypes.data,n,None,1,8)
        direct+=np.array([hits.sum(),count])*weight[h]*prob[j,h]/n
    equivalent=[closure.solve(transform(v,k,roots+100+g),node,closure.FULL)[0] for k in range(32)]
    return g,i,j,y,mu,rounded,*direct,min(equivalent),max(equivalent),M[j]/M.sum(),stats[i,3]

def trace(worst):
    g,i,j=worst[:3]
    w=panel(g)[i]
    r=closure.geometry(8)[j]
    a,b,k=map(int,r[10:13])
    f=ct.CDLL(str(CACHE/'trace.so')).trace_row
    f.argtypes=[P,P,I,P,P]
    f.restype=None
    x=np.array([r[a],1.,1.3,1.5,1.64,1.7,1.9,2.,2.5,3.,4.5],'f')
    assert x.min()>=r[a]
    z=np.empty((11-k,len(x),3,16),'f')
    f(w.ctypes.data,r.ctypes.data,len(x),x.ctypes.data,z.ctypes.data)
    rows=[]
    def margin(y):
        others=y[:10].copy()
        others[a]=-np.inf
        return y[a]-max(others)
    for step,layer in enumerate(z,k):
        for u,(y,h,d) in zip(x,layer):
            flip=np.count_nonzero((y>0)!=(h>0)) if step<10 else 0
            scores=(margin(y),margin(h)) if step==10 else (np.nan,np.nan)
            rows.append((g,i,j,step,u,max(abs(y-h)),flip,max(abs(d)),*scores))
    write(OUT/'trace.tsv',('group','index','line','layer','x','max_abs_difference','mask_disagreements',
           'max_abs_slope','propagated_margin','direct_margin'),rows)

if __name__=='__main__':
    if 'dev' in sys.argv:print(test(0,True))
    else:
        rows=[test(g) for g in GROUPS]
        write(OUT/'extreme.tsv',('group','index','line','sweep','fp64','fp64_rounded_W','direct64','direct32',
              'min_permuted','max_permuted','line_weight','full_score_difference'),rows)
        trace(max(rows,key=lambda r:abs(r[3]-r[4])))
