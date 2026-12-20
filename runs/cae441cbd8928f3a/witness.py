"""Print exact schedules and the two angular boundaries on a worked example."""
import sys
from common import H,K,L,ORDERS,ROOT,SPAN,np,order_string,pool,run,start
from az.tiny import unpack
from experiments.tiny_sectors import measure
from design import FIRST


def cutoffs(w):
    a,r,o=unpack(w)
    d=o[1]-o[0]
    if not ((a*d<0).all() and a.min()<0<a.max()):
        return None
    pos,neg=a.argmax(),a.argmin()
    slopes=-a*d
    z=[]
    for s in (-1,1):
        gate=-(r @ np.maximum(0,s*a))/a
        l,h=gate[pos],gate[neg]
        z.append((slopes@gate)/slopes.sum() if l<h else h)
    return np.array(z)


def explain():
    source=ROOT/('tmp' if 'live' in sys.argv else 'evidence')
    q=np.load(source/f'proof{FIRST}_{H}.npz')['counts'][0]
    t=np.load(source/f'full{FIRST}.npz')['times'][:,1]
    s=start(FIRST)
    print('seed',FIRST,'W0',*s[0])
    choices=[('first',t.argmin(),t),('last by 4096',np.where(q[:,1]<=H,q[:,1],-1).argmax(),q[:,1]),
             ('last full',np.where(t<=2**20,t,-1).argmax(),t),('full miss',np.flatnonzero(t>2**20)[0],t)]
    for name,j,clock in choices:
        when=int(clock[j])
        stop=H if when>2**20 else max(H,when)
        obs,_,_,trace,*_=run(s,pool(FIRST,horizon=stop),ORDERS[[j]],horizon=stop,trace=True)
        end=obs[0,1]
        assert min(when,stop+1)==int(end[1])
        b=int(end[9])+1
        print(name,order_string(j),'T',when if when<=2**20 else 'no hit by 2^20','trace through',stop,'b',b)
        points={*range(0,K*L+1,L),b-1,b,when-SPAN,when-SPAN+1,when,stop}
        print(' step | a0 a1 | d0 d1 | acc tie mirror | cutoffs -,+ when oriented')
        for at in sorted(points):
            if not 0<=at<=stop:
                continue
            w=trace[at,:10]
            p,acc,mirror=measure(unpack(w))
            assert abs(trace[at,10]-acc)<1.e-10
            cut=cutoffs(w)
            if cut is not None:
                check=1-abs(np.arctan(cut)-np.array([-1,1])*np.pi/4).sum()/(2*np.pi)
                assert abs(check-acc)<1.e-10
            values=[*w[:2],*(w[8:]-w[6:8]),acc,p[1],mirror]
            if cut is not None:
                values.extend(cut)
            print(f'{at:6}',*(f'{a:.8f}' for a in values))


if __name__=='__main__':
    explain()
