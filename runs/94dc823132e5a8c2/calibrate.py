"""Explore whether the apparent split survives more accurate population loss matching."""
import sys
from time import process_time
from design import *
from report import Stats
import ctypes as C

def evaluator(*batches):
    val=C.CDLL(str(CACHE/'ce.so')).ce
    val.argtypes=[np.ctypeslib.ndpointer(dtype=float,flags='C_CONTIGUOUS')]*2+[
        np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS'),C.c_int]
    val.restype=C.c_double
    items={id(x):(np.ascontiguousarray(x.T),np.ascontiguousarray(y)) for x,y in batches}
    def evaluate(w,x,y):
        assert not len(x)%64 and x.shape[1]==10 and w.shape==(432,)
        return val(w,*items[id(x)],len(x))
    return evaluate

def run(n,amount):
    from score import scores
    start=process_time()
    main=load(HOME/'live_main.npz')
    prior=load(HOME/'prior_main.npz')
    source=load(HOME/'starts.npz')['states'][:,1,0].astype(float)
    rows=[]
    for i,w in enumerate(source[:n]):
        x=stream(i,32768,3).standard_normal((1024,10),dtype=np.float32).astype(float)
        xc=stream(i,32768,30).standard_normal((amount,10))
        y,yc=labels(x),labels(xc)
        g=main['grad'][i]
        delta=main['after'][i,0]-w
        radius=center_step(delta,g)[1]
        gc=gradient(w,xc,yc)[R]
        batches=[(x,y),(xc,yc)]
        value=evaluator(*batches)
        pair,alignment=double_match(w,delta,g,gc,radius,prior['scores'][i],batches,value)
        edit=(pair-w)-delta
        resid=np.r_[np.max(abs(np.linalg.norm(pair-w,axis=1)-np.linalg.norm(delta))),
                    max(abs(np.linalg.norm(edit,axis=1)-np.linalg.norm(main['allarms'][i,0,0]-w-delta))),
                    max(abs(edit@g)),max(abs(edit[:,R]@gc)),abs(loss(pair[0],x,y)-loss(pair[1],x,y)),
                    abs(loss(pair[0],xc,yc)-loss(pair[1],xc,yc))]
        assert np.max(resid)<1.e-9,resid
        arms=np.vstack((main['allarms'][i,0],main['allarms'][i,4],pair))
        xv=stream(i,32768,31).standard_normal((32768,10))
        yv=labels(xv)
        evaluate=evaluator((xv,yv))
        ce=np.array([evaluate(a,xv,yv) for a in arms])
        if i%16==0:
            np.testing.assert_allclose(ce[0],loss(arms[0],xv,yv),rtol=0,atol=1.e-11)
        xp=stream(i,32768,32).standard_normal((4096,9))
        z=scores(arms,xp)[0]
        rows.append(dict(err=resid,ce=ce,pair=pair,values=z,alignment=alignment))
        if (i+1)%16==0 or i==0: print('calibration',amount,i+1,'CPU',round(process_time()-start,2))
    print('peak residual',np.max([row['err'] for row in rows]))
    if n>4:
        store(HOME/'calibrate.npz',ids=main['ids'][:n],ncal=amount,
              **{k:np.stack([row[k] for row in rows]) for k in rows[0]})

def report():
    d=load(HOME/'calibrate.npz')
    n=len(d['ids'])
    s=Stats(n,5499120)
    print('\nExploratory larger calibration on',n,'ids',d['ids'][[0,-1]])
    print('j31 independent validation CE on 32768 full histories, j32 decisions on 4096 prefixes')
    print('max step length, edit, native and calibration CE slopes, post CE gaps',d['err'].max(0))
    q=d['values'][:,::2]-d['values'][:,1::2]
    c=d['ce'][:,::2]-d['ce'][:,1::2]
    for k,ncal in enumerate((0,2048,int(d['ncal']))):
        print('extra calibration rows',ncal,'G A validation CE and joint')
        print(s.mean(q[:,k,0]),s.mean(q[:,k,1]),s.mean(c[:,k]),
              s.mean((q[:,k,0]>0)&(q[:,k,1]<0)))
    print('large vs none G A validation CE',s.mean(q[:,2,0]-q[:,0,0]),s.mean(q[:,2,1]-q[:,0,1]),
          s.mean(c[:,2]-c[:,0]))

if __name__=='__main__':
    if sys.argv[1]=='report': report()
    else: run(*map(int,sys.argv[1:3]))
