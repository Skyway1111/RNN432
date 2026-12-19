"""Develop local chord rules against exact integration at identical outer nodes."""
from study import *
from functools import cache
from time import process_time,perf_counter
from scipy.special import ndtr,ndtri
import refine
from sweep import sweep

def dll(lib,name,types,restype=ct.c_double):
    fun=getattr(ct.CDLL(str(CACHE/(lib+'.so'))),name)
    fun.argtypes=types
    fun.restype=restype
    return fun
scan=dll('scan','chord',[P,P,P,P,I,P])

def knots(x,idx,high,counts,law):
    u=np.arange(len(idx))
    a,b,f=x[u[:,None],idx].T
    z=[f]
    for j,(l,r,m) in enumerate(zip((f,b,a),(b,a,np.full_like(a,high)),counts)):
        for i in range(1,m+1):
            t=i/m
            if j==0: t=1-(1-t)**law[0]
            elif j==1: t=t**law[1]/(t**law[1]+(1-t)**law[1])
            else: t=t**law[2]
            if i==m: v=r
            elif law[3]=='x':
                if j==2: v=l+np.minimum(2.,r-l)*t
                else: v=l+(r-l)*t
            else:
                v=-ndtri(ndtr(-l)*(1-t)+ndtr(-r)*t)
            z.append(v)
    return np.column_stack(z)

def pack(x,idx,factor,high,values):
    tmp=np.column_stack([x,idx[:,:2],factor,1/(ndtr(-values[:,0])-ndtr(-high)),values])
    count=np.zeros(10,np.int32)
    ix=[]
    valid=[]
    for k in range(2,10):
        g=np.nonzero(idx[:,2]==k)[0]
        count[k]=(len(g)+15)//16
        if not len(g):continue
        ix.extend(np.pad(g,(0,-len(g)%16),mode='edge'))
        valid.extend(np.arange(count[k]*16)<len(g))
    p=tmp[ix].astype('f')
    p[~np.array(valid),12:15]=0
    return p.reshape(-1,16,p.shape[1]).transpose(0,2,1).copy(),count,np.nonzero(valid)[0][np.argsort(np.array(ix)[valid])]

def chord(w,packet,n,mode=0):
    p,c,ix=packet
    result=np.empty((len(p),3,mode+1,16),'f')
    value=scan(w.ctypes.data,p.ctypes.data,c.ctypes.data,n.ctypes.data,mode,result.ctypes.data)
    return value,result.transpose(0,3,1,2).reshape(-1,3,mode+1)[ix]

def pilot(n=8,sample=1,full=0):
    x,idx,wt,size,f,high=refine.grid(n,2400010)
    wires=dev(sample,2*sample if full else 0)
    print('cases',len(wires),'lines',len(x),'high',high,flush=True)
    t=process_time()
    truth=np.stack([sweep(unpack(w),x,idx,high)[:,:3] for w in wires])
    print('exact time',process_time()-t,'mean error rate',np.mean(1-(truth*f).sum((1,2))),flush=True)
    print('knots/law/gain, location μ, RMS, component biases, ray MSE x1e6, us, rows')
    w32=wires.astype('f')
    for width in ((2,2,2),(2,4,4),(4,4,4),(4,6,6),(6,8,8)):
        c=np.array(width,np.int32)
        for law in ((1.,1.,1.,'u'),(1.,1.,1.,'x'),(1.,1.,1.6,'u'),(1.,1.,1.5,'x'),(.75,1.6,1.4,'u')):
            values=knots(x,idx,high,c,law)
            packet=pack(x,idx,f,high,values)
            t=process_time()
            res=[chord(w,packet,c,1) for w in w32]
            spent=process_time()-t
            a=np.stack([v for _,v in res]).astype(float)
            np.testing.assert_allclose((a[...,0]*f).sum((1,2)),[z for z,v in res],atol=3e-5)
            fine=(a[...,0]-truth)
            diff=(a[...,0]-a[...,1])
            v=(diff*f).sum((1,2));u=(fine*f).sum((1,2))
            gain=-(u@v)/(v@v)
            for g in (0.,.25,gain):
                errors=(fine+diff*g)
                parts=(errors*f).sum(1)
                total=parts.sum(1)
                rms=np.sqrt(np.mean(total**2))
                print(''.join(map(str,width)),''.join(map(str,law)),f'{g:5.2f}',np.round(np.r_[total.mean(),rms,parts.mean(0)]*1e3,3),
                      round((errors.sum(2)**2@wt).mean()*1e6,2),round(spent*1e6/len(res),2),flush=True)
if __name__=='__main__':
    import sys
    pilot(*map(int,sys.argv[1:]))
