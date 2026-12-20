"""Disjoint calibration of tile widths and a strong all-point time control."""
import numpy as np
from controls import timed_weights, clock, load_ticks, pin, bank, iid
from fast import CAPS, DIR, h, pack, run, all_points, fn, P, I


def med(t):
    return np.median(np.median(t,1),0)


def pilot():
    before=load_ticks()
    rng=np.random.default_rng(5460041)
    s=rng.bit_generator.random_raw(32)
    ws=timed_weights(5460040)
    x=np.linspace(-8,8,1<<19,dtype='f')
    z=np.empty(len(x))
    fn('fast','survival',P,I,P)(x.ctypes.data,len(x),z.ctypes.data)
    e=np.max(abs(z-h.ndtr(-x.astype(float))))
    print("normal table max absolute error",e)
    assert e<1e-12
    f=fn('erfc','query',P,P,P,P,P,P,I)
    grid=[tuple(map(pack,h.layout(b,5460042))) for b in CAPS]
    pin(before)
    sizes=2**np.arange(8,20)
    tiles=[]
    for n in sizes:
        a,b,_,_=bank(ws[0],n,s)
        width=5 if n<32768 else 3
        t=np.empty((6,width,3,2))
        for k in range(width):
            for i,w in enumerate(ws[::3]):
                for j in rng.permutation(6):
                    ix=j//2
                    mode=[5,0,6][ix]
                    ar=[None,a,b][ix]
                    t[i,k,ix,j%2]=iid(mode,w,n,s,ar,4+4*(j%2))[0]
        print('n',n,'ns/row fresh4/8, bank4/8, ordered4/8', (med(t).ravel()/n).round(2),flush=True)
        tiles.append(4+4*med(t).argmin(-1))
    matched=[]
    for cap,(early,late) in zip(CAPS,grid):
        base=pack(all_points(cap,5460042))
        tc=np.empty((len(ws),3,3))
        error=[]
        for j in range(3):
            for i,w in enumerate(ws):
                r=np.zeros((2,4))
                for a in rng.permutation(3):
                    if a==0: tc[i,j,a],y,_=run(w,early,late)
                    if a==1: tc[i,j,a]=f(w.ctypes.data,early.ctypes.data,late.ctypes.data,r.ctypes.data,None,None,0)
                    if a==2: tc[i,j,a]=run(w,base)[0]
                error.append(abs(y-r))
        th,te,tp=med(tc)
        print('cap',cap,'H, erfc, P us', (med(tc)/1e3).round(3),'max erfc change',np.max(error,axis=(0,1)))
        proposal=cap*th/tp
        cases=[]
        for step in range(3):
            mcap=int(round(proposal/2880))*2880
            px=pack(all_points(mcap,5460043))
            t=np.array([[run(w,px)[0] for _ in range(3)] for w in ws[::3]])
            ratio=med(t)/th
            cases.append((abs(ratio-1),mcap))
            print("new cap and price ratio to H",mcap,ratio,flush=True)
            proposal=mcap/ratio
        matched.append(min(cases)[1])
    print("selected",matched,tiles)
    np.savez(DIR/'calibration.npz',sizes=sizes,tiles=tiles,matched=matched)


if __name__=='__main__':
    pilot()
