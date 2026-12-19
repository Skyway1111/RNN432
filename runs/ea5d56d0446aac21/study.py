"""Development checkpoint forks. All stochastic inputs are independent PCG64 rows."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
from itertools import chain
import io, subprocess, ctypes as C
import numpy as np
from scipy.special import ndtr, ndtri

HOME=Path(__file__).resolve().parent
TMP=HOME/'.cache'
AGES=[16384,4096,65536,8192,8192,8192,32768,32768]
SRC=('e446af8670b16cb9cb44cd9d18c63e25e04e9b46:runs/2231b09a2ca17ca1/prefix.npz',
     '4d365a7be2985586d7537df6b116ee7b31a0d75f:runs/f82d2b974f008f2b/')
METRICS=('G A switch hit wrong hw gain hg loss hl rank3 hr absent ha outside ho pair hp '
         'Gpair Glast Gother absG absP absL absO low middle high hlow hmiddle hhigh '
         'anyhit otherwrong how othergain otherloss').split()
assert len(METRICS)==36
def sz(g): return (4,3) if g in (3,5) else (16,10)
def key(g,i,j):
    if g==6: return 5208000+6*i+j
    if g==7: return 5209500+6*i+j
    return 5200000+(2000*g if g<4 else 9100+(g-4)*200)+i*10+j
def rng(seed):
    assert 5200000<=seed<=5209999
    return np.random.Generator(np.random.PCG64(seed))
def norm(x): return np.linalg.norm(x,axis=-1,keepdims=True)
def unit(x): return x/np.maximum(1.e-26,norm(x))
def digest(*x):
    h=sha256()
    for a in x: h.update(np.ascontiguousarray(a))
    return h.hexdigest()

def save(path,**data):
    for k,a in data.items():
        if np.asarray(a).dtype.kind not in 'US':
            assert np.isfinite(a).all(),k
    if path.exists():
        with np.load(path) as saved:
            assert data.keys()==set(saved)
            for k,a in data.items(): np.testing.assert_array_equal(saved[k],a,err_msg=k)
        label='replay'
    else:
        np.savez(path,**data)
        label='saved'
    print(label,path.name,digest(*data.values()))

@lru_cache(None)
def raw(g):
    d,n=sz(g)
    src=SRC[0] if g<3 else SRC[1]+f'{d}x{n}.npz'
    buf=subprocess.check_output(['git','show',src])
    with np.load(io.BytesIO(buf)) as z:
        if g<3:
            i=list(z['ages']).index(AGES[g])
            state=z['state'][:,i]
            assert state.shape==(128,3,432)
            seeds=np.arange(2322000,2322128)
        else:
            state=z['cut'][:,2 if g>=6 else 1]
            seeds=z['init']
            np.testing.assert_array_equal(state[...,d:d+d*d],state[...,-d*d:])
            state=state[...,:-d*d]
            if g in (4,5): seeds,state=seeds[-8:],state[-8:]
            if g==7: seeds,state=seeds[128:184],state[128:184]
    assert (state[:,2]>=0).all()
    print('source',src,sha256(buf).hexdigest(),'init',seeds[[0,-1]],'age',AGES[g])
    return state.copy(),seeds.copy()

def unpack(w,d):
    return w[:d], w[d:d+d*d].reshape(d,d), w[d+d*d:].reshape(-1,d)

def rate(d,age):
    return .04/np.sqrt(d)*min(1.,age/16384)*max(.01,.01**(2*age/2**20))

def draw(g,i,j,num):
    return rng(key(g,i,j)).standard_normal((num,sz(g)[1]-1))

def grad(w,d,x):
    """Batch-mean CE derivative, stable index tie on second ascending from the end."""
    a,r,o=unpack(w,d)
    y=np.argsort(x,axis=1,kind='stable')[:,-2]
    h=[np.zeros((len(x),d),dtype=x.dtype)]
    for t in x.T: h.append(np.maximum(h[-1]@r.T+t[:,None]*a,0))
    p=h[-1]@o.T
    p-=p.max(axis=1,keepdims=True)
    np.exp(p,out=p)
    p/=p.sum(axis=1,keepdims=True)
    p[np.arange(len(x)),y]-=1
    p/=len(x)
    go=p.T@h[-1]
    v=p@o
    ga,gr=np.zeros_like(a),np.zeros_like(r)
    for j in range(x.shape[1]-1,-1,-1):
        v*=h[j+1]>0
        ga+=x[:,j]@v
        if j:
            gr+=v.T@h[j]
            v=v@r
    return np.concatenate((ga,gr.ravel(),go.ravel()))

def adam(state,gradient,d,age):
    w,m,v=state
    t=age+1
    a=rate(d,age)
    mp=m+.1*(gradient-m)
    vp=.999*v+.001*gradient**2
    wp=w*(1.-.001*a)-a/(1-.9**t)*mp/(np.sqrt(vp)/np.sqrt(1-.999**t)+1.e-8)
    return wp,mp,vp

def inputs(g,i,j,B):
    return rng(key(g,i,j)).standard_normal((B,1024,sz(g)[1]),dtype=np.float32)

def prior(g,i):
    """Estimate E[d(gradient)] and compare d(E[gradient]), single batch and zero-gradient drift."""
    d,n=sz(g)
    state=raw(g)[0][i].astype(float)
    gs=np.array([grad(state[0],d,x.astype(float)) for x in inputs(g,i,0,32)])
    steps=adam(state,gs,d,AGES[g])[0]-state[0]
    mean=gs.mean(0)
    controls=adam(state,np.stack([mean,mean*0]),d,AGES[g])[0]-state[0]
    return np.stack([steps.mean(0),*controls,steps[0]]),mean,steps

def directions(g,i,step,gradient):
    """Rotate only the recurrent update, keeping its CE-gradient component."""
    d,n=sz(g)
    rr=slice(d,d+d*d)
    z=rng(key(g,i,1)).standard_normal((8,d*d))
    u=unit(gradient[rr])
    v=step[rr]
    along=u*(u@v)
    orth=v-along
    t=unit(orth)
    z=unit(z-(z@u)[:,None]*u-(z@t)[:,None]*t)
    moves=np.tile(step,(8,2,1))
    moves[:,:,rr]=along+.96*orth+(.28*norm(orth))*np.stack([z,-z],axis=1)
    resid=np.array([np.max(np.abs(norm(moves[:,:,rr])-norm(v))),
                    np.ptp(norm(moves[:,:,rr]-v)),
                    np.max(np.abs((moves[:,:,rr]-v)@gradient[rr]))])
    assert np.max(resid)<2.e-12,resid
    return moves.reshape(16,-1),resid

class Prefix:
    def __init__(self,w,x,d):
        self.w=w
        self.x=x
        self.d=d
        self.n=x.shape[1]+1
        self.a,self.r,self.o=unpack(w,d)
        self.h,self.b=self.advance(w)
        ix=x.argsort()[:,[-1,-2]]
        m,s=np.take_along_axis(x,ix,axis=1).T
        self.labels=np.ascontiguousarray(np.column_stack([ix,s,m,ndtr(s)-ndtr(-m)]))
        self.zero=np.zeros_like(self.b)
        self.base=(self.params(w),self.b,0,self.zero)

    def params(self,w):
        a,_,o=unpack(w,self.d)
        return np.r_[a,o.T.ravel()]

    def advance(self,w):
        a,r,_=unpack(w,self.d)
        h=[np.zeros((len(self.x),self.d))]
        for t in self.x.T: h.append(np.maximum(h[-1]@r.T+t[:,None]*a,0))
        return h,h[-1]@r.T

    def full(self,step):
        h,b=self.advance(self.w+step)
        mask=np.zeros(len(self.x),dtype=bool)
        for u,v in zip(self.h[1:],h[1:]):
            mask|=((u>0)!=(v>0)).any(1)
        return (self.params(self.w+step),b,0,self.zero),mask

    def secant(self,step):
        b=self.advance(self.w+step*.5)[1]
        return self.params(self.w+step),2*b-self.b,0,self.zero

    def linear(self,step):
        a,r,_=unpack(step,self.d)
        v=self.zero
        for j,t in enumerate(self.x.T):
            v=(v@self.r.T+self.h[j]@r.T+t[:,None]*a)*(self.h[j+1]>0)
        pre=v@self.r.T
        return self.params(self.w+step),self.b+pre+self.h[-1]@r.T,1,pre

    def arrays(self,models):
        return tuple(np.ascontiguousarray(x,dtype=np.int32 if i==2 else float)
                     for i,x in enumerate(zip(*models)))

    def sweep(self,models,cal=False):
        data=self.arrays(models)
        m,k=len(self.x),len(models)
        shape=(k,m) if cal else (k-1,m,len(METRICS))
        out=np.zeros(shape)
        parts=np.zeros((k-1,m,10)) if not cal else np.empty(0)
        lib.integrate(self.d,self.n,m,k,*ptr(self.labels,*data,out,parts),int(cal))
        return out,parts

    def inspect(self,model,j):
        w,r,mode,p=self.arrays([self.base,model])
        out=np.empty(2049)
        z=r[:,j].copy()
        lib.inspect(self.d,self.n,*ptr(w,z),int(mode[1]),*ptr(p[1,j],out))
        return out[1:1+2*int(out[0])].reshape(-1,2)

    def soft(self,model,nodes=8,T=1.):
        # Conditional quantile midpoints on each true label band.
        a,o=model[0][:self.d],model[0][self.d:].reshape(self.d,self.n)
        ia,ib,s,m,off=self.labels.T
        i=np.arange(len(s))
        ia=ia.astype(int); ib=ib.astype(int)
        answer=np.zeros((len(i),2))
        h=(np.arange(nodes)+.5)/nodes
        for band,(u,v) in enumerate(zip((np.zeros_like(m),ndtr(s),ndtr(m)),(ndtr(s),ndtr(m),np.ones_like(m)))):
            z=ndtri(np.minimum(u[:,None]+(v-u)[:,None]*h,1.-1.e-16))
            y=np.maximum(model[1][:,None]+z[:,:,None]*a,0)@o
            y/=T
            y-=y.max(2,keepdims=True)
            np.exp(y,out=y)
            y/=y.sum(2,keepdims=True)
            p=y.mean(1)
            answer[:,0]+=.5*(v-u)*(band-1+off)*(p[i,ia]-p[i,ib])
            label=(ib,self.n-1,ia)[band]
            answer[:,1]+=(v-u)*p[i,label]
        return answer

def variant(model,mode): return (*model[:2],mode,model[-1])
def ptr(*arrays):
    for a in arrays:
        assert a.flags.c_contiguous, (a.shape,a.strides)
        yield C.c_void_p(a.ctypes.data)
lib=C.CDLL(str(TMP/'intervals.so'))
lib.integrate.restype=lib.inspect.restype=None
lib.integrate.argtypes=[C.c_int]*4+[C.c_void_p]*7+[C.c_int]
lib.inspect.argtypes=[C.c_int]*2+[C.c_void_p]*2+[C.c_int]+[C.c_void_p]*2
