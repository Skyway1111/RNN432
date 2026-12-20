"""Central range fixed-gate alternative after seeing the primary residual."""
from time import process_time_ns
import sys
import numpy as np
from scipy.special import ndtr
from design import D,TMP,F64,I32,INT,kernel,FLAGS,drives,unpack,variants,digest
from blind import locked

N=2048
TS=(2,3,4)
ARMS=('clean','noise','swap')


def forecast(w,x):
    f=kernel(D/'box.cpp','projectbox',(INT,INT,INT,F64,F64,F64,F64,I32),*FLAGS)
    d,b=drives(w,x)
    y=np.empty((len(TS),2,len(x),8),np.int32)
    u=np.ascontiguousarray(x[:,-2:])
    for j,t in enumerate(TS):
        for mode in (0,1):
            f(len(x),t,mode,w,d,b,u,y[j,mode])
    assert y.min()>=0 and y.max()<=16
    assert np.all(y[:,0,:,3]<=y[:,1,:,3])
    return y.astype(np.uint8)


def check(w,x,forecast):
    a,r,o=unpack(w)
    d,b=drives(w,x)
    native=((b+x[:,9:10]*a).clip(min=0)@o.T).argmax(1)
    results=[]
    for t,ys in zip(TS,forecast):
        inside=(np.abs(x[:,8:])<=t).all(1)
        one_inside=(np.abs(x[:,9])<=t)
        for y in ys:
            assert not np.any((y[:,0]!=native)&inside)
            assert not np.any((y[:,1]!=native)&one_inside)
        # Independent full hidden-vector extrema at every knot including duplicates.
        ends=np.column_stack((np.full(16,-t),np.full(16,t),np.clip(-d[:16]/a,-t,t)))
        v=np.maximum(d[:16,None,:]+ends[:,:,None]*a,0)@r.T
        changing=((v.min(1)<t*abs(a)) & (v.max(1)>-t*abs(a))).sum(1)
        np.testing.assert_array_equal(changing,ys[0,:16,3])
        def terms(y):
            choice,one,k,h,f,g,live,on=y.astype(float).T
            query=k+(k+2)*h+10*(2+k+h)
            return np.array([len(y),inside.sum(),(choice!=native).sum(),(one!=native).sum(),k.sum(),h.sum(),
                  live.sum(),query.sum(),(32*f+(k+2)*(k+16*(1+k))+10*(3+k)*g).sum(),
                  (10+11*live).sum(),(20*on).sum(),(k+h<=12).sum(),(live<=6).sum()])
        results.append([terms(y) for y in ys])
    return np.array(results)


def timing(v,x):
    fn=kernel(D/'box.cpp','boxbench',(INT,INT,INT,INT,F64,F64,F64,I32,F64),*FLAGS)
    n=len(x)
    d=drives(v,x)[0]
    g=np.random.default_rng(5647109)
    save=np.empty((n,256))
    values=[]
    for k in (1,64):
        z=g.uniform(-3,3,(n,k,2))
        y=np.empty((n,k),np.int32)
        for mode in range(5):
            times=[]
            for _ in range(5):
                t=process_time_ns()
                fn(n,3,mode,k,v,d,z,y,save)
                times.append((process_time_ns()-t)/n)
            values.append(np.median(times))
            if mode==0: stock=y.copy()
            if mode!=1: np.testing.assert_array_equal(y,stock)
    return values


def report(data,bench):
    print('Fresh central range exact controls. n=60 x 2048. No observed disagreement within range.')
    print('arm T | bound1 bound2 observedOutside | missBox missSingle | live9 live10 looser10 single | MAC boxQuery boxSetupCore singleQuery singleSetupCore | P(totalLive<=12) P(single<=6)')
    for arm,entry in zip(ARMS,data.sum(0)):
        for t,(exact,loose) in zip(TS,entry):
            n,inside,wrong,miss,k,h,live,query,setup,single,prep,few,small=exact
            u=2*ndtr(-t)
            print(arm,t,*(f'{v:.7g}' for v in (u,u*(2-u),1-inside/n,wrong/n,miss/n,k/n,h/n,loose[5]/n,
                                              live/n,query/n,setup/n,single/n,prep/n,few/n,small/n)))
    print('T=3 measured process ns/prefix, 8 starts x 5 medians, uniform square. k stock setup directBox savedQuery looserBox')
    for k,times in zip((1,64),np.median(bench,axis=0).reshape(2,5)): print(k,*times.round(2))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='smoke':
        g=np.random.default_rng(5649111)
        w=g.normal(size=432)*.18
        x=g.normal(size=(256,10))
        print('disjoint box smoke',check(w,x,forecast(w,x)).shape,'benchmark',timing(w,x))
    elif mode=='report':
        with np.load(D/'box.npz') as z: report(z['data'],z['bench'])
    else:
        jobs,w,_=locked()
        weights=w[jobs[:,1]==65536]
        data=[]; bench=[]; hashes=[]
        for j,v in enumerate(weights):
            x=np.random.default_rng([5647100,j]).normal(size=(N,10))
            task=variants(v,j)
            group=[task[i] for i in (0,1,4)]
            forecasts=np.array([forecast(u,x) for u in group])
            hashes.append(digest((forecasts,)))
            if mode!='before':
                assert hashes[-1]==(D/'box_lock.txt').read_text().splitlines()[j]
                data.append([check(u,x,y) for u,y in zip(group,forecasts)])
                if j<8 and mode=='score': bench.append(timing(v,x))
        if mode=='before':
            (D/'box_lock.txt').write_text('\n'.join(hashes)+'\n')
        elif mode=='score':
            np.savez_compressed(D/'box.npz',data=data,bench=bench)
            report(np.array(data),bench)
        else:
            with np.load(D/'box.npz') as z: np.testing.assert_array_equal(z['data'],data)
            print('Exact range forecast and responses reproduced')
