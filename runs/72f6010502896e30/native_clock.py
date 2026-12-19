"""Native single-query stopwatch. Geometry cached and rebuilt, one pinned core."""
from functools import cache
from time import process_time
import sys
import closure
import line
import points
from study import *

ARM=('sweep','line','cold','parentcold','fresh64','fresh32','stagger','lattice','k16','k4')
REPS=3
class Job(ct.Structure):
    _fields_=[('p',P*16),('seed',ct.c_uint64),('d',I*7)]

elapsed=ct.CDLL(str(CACHE/'clock.so')).elapsed
elapsed.argtypes=[P,I,I,P]
elapsed.restype=ct.c_int64

@cache
def uniform(k):
    lib=[ct.cast(f,P) for f in (closure.kernel(),closure.builder(),line.engine(),line.builder(),
                                  speed,points.points(),points.lattice_fn())]
    bank,shape,*_=points.grid(k)
    lat=points.lattice(k)[0]
    return lib,(closure.geometry(k),line.geometry(k),line.schedule(k),bank,shape,lat)

def job(k,w,z,state):
    lib,arrays=uniform(k)
    ptrs=[a.ctypes.data for a in (w,z,*arrays,state)]
    return Job((P*16)(*lib,*ptrs),closure.raw(closure.SEEDS[k],k),
               (I*7)(k,CAPS[k],12 if k<2 else 4,line.MULT[k],line.SEED,len(arrays[-2]),arrays[-1].shape[1]))

def rows(count):
    return 16*np.maximum(1,np.ceil(np.asarray(count)/16).astype(np.int64))

def count(t,n):
    return rows(np.median(t[...,:4,None]*n[...,None,:]/t[...,None,4:6],axis=-3))

def measure(W,root,group,narms=8,matched=None):
    os.sched_setaffinity(0,{3})
    fp=W.astype('f')
    n=len(W)
    gen=rng(root,group)
    state=rng(root+1,group).bit_generator.random_raw((4,8))
    sec=np.zeros((n,9,REPS,narms),np.int64)
    ns=np.zeros((n,9,REPS,2),np.int64)
    y=ct.c_double()
    pred=np.zeros((n,9,6),float)
    limit=process_time()
    for k in range(9):
        j=job(k,W[0],fp[0],state)
        for arm in range(narms):elapsed(ct.byref(j),arm,4096,ct.byref(y))
    for h,id in enumerate(gen.permutation(n*9)):
        i,k=divmod(int(id),9)
        j=job(k,W[i],fp[i],state)
        for rep,ratio in enumerate((.8,1,1.25)):
            ns[i,k,rep]=rows((CAPS[k]//2880)*ratio*np.array([1.,2.])) if matched is None else matched[i,k]
            for a in gen.permutation(narms):
                dr=ns[i,k,rep,int(a!=4)]
                sec[i,k,rep,a]=elapsed(ct.byref(j),int(a),int(dr),ct.byref(y))
                if a<4 or a in (6,7):
                    t=a if a<4 else a-2
                    if rep and pred[i,k,t]!=y.value:raise AssertionError((i,k,a,rep))
                    pred[i,k,t]=y.value
        if (h+1)%576==0:print(group,h+1,round(process_time()-limit,2),flush=True)
    np.testing.assert_array_equal(pred[:,:,:2],pred[:,:,2:4])
    assert np.all(sec>0)
    return dict(clock=sec,rows=ns,matched=count(sec,ns),values=pred,W=np.array([sha(w) for w in W]))

def pilot(n):
    W=dev(n)
    t=process_time()
    m=measure(W,2400350,0,10)
    for k in range(9):
        g=closure.geometry(k)
        for i,w in enumerate(W):
            a=closure.solve(w,g,int(CAPS[k]),trace=True)[0]
            b=line.solve(w,line.geometry(k),line.schedule(k),int(CAPS[k]),trace=True)[0]
            z=w.astype('f')
            v=points.apply(z,points.grid(k),record=True)[0]
            l=points.evaluate_lattice(z,points.lattice(k))
            np.testing.assert_allclose([a,b,v,l],m['values'][i,k,[0,1,4,5]],atol=2e-7,rtol=0)
    print(ARM)
    print('us',np.round(np.median(m['clock'],axis=(0,2))*1e-3,1))
    print('rows / dense',np.round(np.median(m['matched'][:,:,:2],axis=0)/(CAPS[:,None,None]//2880),3))
    print('time',process_time()-t,flush=True)

if __name__=='__main__':
    pilot(int(sys.argv[1]))
