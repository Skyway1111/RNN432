"""Cost and parity gate using only a development key."""
import resource, time
import numpy as np
from scipy.special import logsumexp
from az.learner import initial, advance
from az.panel import choices
from experiments.lessons.choose import select
from experiments.lessons.measure import hit

def main():
    g=np.random.default_rng(5659000)
    u=initial(5659000)
    x=g.standard_normal((8,2,10,1024),dtype="f")
    h=x[0].transpose(0,2,1).reshape(-1,10).astype(float)
    v=np.zeros((len(h),16))
    for xi in h.T:
        v=np.maximum(v@u[0,16:272].reshape(16,16).T + xi[:,None]*u[0,:16],0)
    z=v@u[0,272:].reshape(10,16).T
    d,y=choices(u[0],h)
    np.testing.assert_array_equal(y, h.argsort(1)[:,-2])
    np.testing.assert_array_equal(d,z.argmax(1))
    q=z[np.arange(len(y)),y]-logsumexp(z,axis=1)
    for sign in [1,-1]:
        curr=u.copy()
        oracle=u.copy()
        mask=select(curr,0,x,"easy" if sign>0 else "-easy")
        err=mask[0]!=(sign*(q[1024:]-q[:1024])>0)
        assert np.all(abs(q[1024:]-q[:1024])[err]<2e-5)
        advance(oracle,0,np.where(mask[:,None],x[:,1],x[:,0]))
        np.testing.assert_array_equal(curr,oracle)
        print("selection",sign,"mismatches",err.sum(),"fixed replay all W,m,v exact")
    np.testing.assert_array_equal(hit(np.array([[1,1,0,1,1,1],[1,1,0,1,1,0]])), [2048,2560])
    t=time.process_time()
    x=g.standard_normal((512,2,10,1024),dtype="f")
    a=time.process_time()
    select(u,0,x,"easy")
    b=time.process_time()
    advance(u,512,x[:,0].copy())
    c=time.process_time()
    choices(np.stack([u[0]]*16),g.normal(size=(32768,10)))
    e=time.process_time()
    print("CPU seconds for 512 candidate draws, selection, ordinary, 16x32768 eval",np.diff([t,a,b,c,e]))
    print("CPU self",time.process_time(),"compiler",resource.getrusage(resource.RUSAGE_CHILDREN),"rss KiB",resource.getrusage(0).ru_maxrss)
if __name__=="__main__": main()
