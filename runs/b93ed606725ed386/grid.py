"""Shared #2445 projection, evaluated separately from FP64 physical controls."""
import ctypes as ct
import hashlib
import sys
import time
import numpy as np
from scipy.special import ndtr,ndtri
from nodes import nodes,TMP,HERE,PLACES
from design import design
from study import read_model,rng,ptr,P,I,LIB,NETS,SCALES,free_slots,edges,contexts,cond

FAST=ct.CDLL(str(TMP/'fast.so'))
NATIVE=ct.CDLL(str(TMP/'choices.so'))
for engine in (LIB,FAST):
    engine.shared.argtypes=[P,I,P,P,P,P]
    engine.shared.restype=None
LIB.pair.argtypes=[P,I,P,P,I,I,I,P,P]
LIB.pair.restype=None
NATIVE.choices.argtypes=[I,I,P,P,P,P]
NATIVE.choices.restype=None

def forecast(w,c,engine=FAST):
    c=np.ascontiguousarray(c)
    z=design(c,4,2,'near')
    p=np.zeros((len(c),240,7,3))
    charge=np.zeros((len(c),4))
    engine.shared(ptr(w),len(c),ptr(c),ptr(z),ptr(p),ptr(charge))
    assert np.isfinite(p).all() and p.min()>=-1e-8 and p.max()<=1+1e-8
    assert np.all(charge[:,0]>0)
    return p,charge

def individual(w,c):
    z=design(c,4,2,'near')
    p=np.zeros((len(c),7,3))
    cost=np.zeros((len(c),4))
    LIB.pair(ptr(w),len(c),ptr(c),ptr(z),4,2,6,ptr(p),ptr(cost))
    assert np.isfinite(p).all() and p.min()>=-1e-8 and p.max()<=1+1e-8
    return p,cost

def classify(w,x):
    n=x.shape[1]
    assert x.shape==(10,n) and n%32==0
    p=np.empty(n,np.int32)
    y=np.empty_like(p)
    NATIVE.choices(1,n,ptr(w),ptr(x),p.ctypes.data,y.ctypes.data)
    return p,y

def validate(w,x,p,y):
    h=np.zeros((len(y),16))
    for v in x: h=np.maximum(0,h@w[16:272].reshape(16,16).T+v[:,None]*w[:16])
    np.testing.assert_array_equal((h@w[272:].reshape(10,16).T).argmax(1),p)
    np.testing.assert_array_equal(np.argsort(-x,axis=0,kind='stable')[1],y)

def layout(places):
    i,j,k=places.T
    u=free_slots(places)
    a=np.stack([np.broadcast_to(h[:,None],u.shape) for h in (i,j,k)]+[u],axis=0)
    mask=np.ones((10,len(i)*7),bool)
    mask[a.reshape(4,-1),np.arange(len(i)*7)]=False
    lower=np.nonzero(mask.T)[1].reshape(len(i),7,6).transpose(2,0,1)
    slots=np.concatenate([a,lower]).reshape(10,-1)
    return slots,np.stack([j,k,i],axis=1)

SLOTS,LABELS=layout(PLACES)
def physical(w,c,n,g,check=False):
    # Time-major groups of placement, fourth slot, band, draw. Validate labels by sorting.
    x=np.empty((10,1680,3,n))
    z=np.empty_like(x)
    h=edges(c)
    out=[]
    for row,e in zip(c,h):
        z[0]=row[3]
        z[1]=row[4]
        z[3]=row[5]
        g.random(out=z[4:])
        z[4:]*=ndtr(row[5])
        ndtri(z[4:],out=z[4:])
        g.random(out=z[2])
        z[2]*=(e[:-1]-e[1:])[:,None]
        z[2]+=e[1:,None]
        ndtri(z[2],out=z[2])
        z[2]*=-1
        x[SLOTS,np.arange(1680)]=z
        a=x.reshape(10,-1)
        p,y=classify(w,a)
        if check:
            validate(w,a,p,y)
            assert np.all(y.reshape(240,7,3,n)==LABELS[:,None,:,None])
            assert np.all(np.argsort(-a,axis=0)[3].reshape(1680,3,n)==SLOTS[3,:,None,None])
        out.append((p==y).reshape(240,7,3,n).sum(-1,dtype=np.uint16))
    return np.stack(out)

def direct(w,n,g):
    count=0
    for _ in range(n//65536):
        p,y=classify(w,g.standard_normal((10,65536)))
        count+=int((p==y).sum())
    return count

def pilot():
    c,xyz,names,q=nodes()
    w=read_model(0)+.004*rng(5540010).normal(size=432)
    z=c[[0,25,80,121,183,196,223,260,275,314,327,350,400,406,499,516]]
    for engine in (FAST,LIB):
        start=time.process_time()
        p,cost=forecast(w,z,engine)
        print(engine._name,len(z),time.process_time()-start,'s, charge/node',cost.mean(0))
        if engine==FAST: old,cc=p,cost
    print('shared comparison',abs(p-old).max(),abs(cost[:,:3]-cc[:,:3]).max())
    np.testing.assert_allclose(old,p,atol=1e-9,rtol=0)
    np.testing.assert_allclose(cc[:,:3],cost[:,:3],atol=5e3,rtol=.0001)
    start=time.process_time()
    physical(w,z[:2],8,rng(5540011),True)
    print('physical 80640 choices verified',time.process_time()-start)
    for n in (4,8,16):
        start=time.process_time()
        v=physical(w,z,n,rng(5540012,n))
        print('physical',n,'s/node',(time.process_time()-start)/len(z))
    start=time.process_time()
    direct(w,2**20,rng(5540013))
    print('direct per M',time.process_time()-start)
    start=time.process_time()
    zz=contexts(rng(5540014),128)
    pp,co=individual(w,zz)
    print('individual 128',time.process_time()-start)
if __name__=='__main__': globals()[sys.argv[1]]()
