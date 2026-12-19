"""Independent rational support, forecast timing and carry-over audit."""
import numpy as np

from geometry import regions,support
from model import A,B,C,K,L,J,D,E,ROOT,T0
from record import boundary,eta
from study import load
from trial import POS,PAIR


def feasible(planes):
    lo=hi=None
    for a,b in planes:
        if a==0:
            if b<=0:
                return False
        elif a>0:
            if lo is None or -b*lo[1]>a*lo[0]:
                lo=(-b,a)
        elif hi is None or b*hi[1]<-a*hi[0]:
            hi=(b,-a)
    return lo is None or hi is None or lo[0]*hi[1]<hi[0]*lo[1]


def exact(w,p):
    ratios=[float(x).as_integer_ratio() for x in w]
    scale=max(x[1] for x in ratios)
    a,b,c,k,l,j,d,e=[x*(scale//z) for x,z in ratios]
    result=0
    for x in (-1,1):
        r,s=max(a*x,0),max(b*x,0)
        u=l*r+j*s
        z=c*r+k*s
        lines=((scale*a,u),(scale*b,z))
        for mask in range(4):
            cond=[]
            for idx,(g,h) in enumerate(lines):
                if (1<<idx)&mask:
                    cond.append((g,h))
                elif g or h:
                    cond.append((-g,-h))
            y=d if mask&1 else 0
            f=e if mask&2 else 0
            aa=p*scale*(y*a+f*b)
            bb=p*(y*u+f*z)
            if feasible([*cond,(aa,bb)]):
                result|=2
            if feasible([*cond,(-aa,-bb)]):
                result|=1
            if result==3:
                return 3
    return result


def bilateral(w):
    ratios=[float(x).as_integer_ratio() for x in w]
    scale=max(z for _,z in ratios)
    a,b,c,k,l,j,d,e=[x*(scale//z) for x,z in ratios]
    assert a*b!=0
    if d*e>=0:
        return False
    if a*b<0:
        return True
    a,b=abs(a),abs(b)
    gate=b*(l*a+j*b)-a*(c*a+k*b)
    return d*gate*(a*d+b*e)<0


def windows(z,info):
    pos,order,h=info[:,:3].astype(int).T
    sim=z.copy()
    nxt=np.empty((len(z),24,3,8))
    for i in range(24):
        w,m,v=sim.transpose(1,2,0)
        g=np.zeros_like(w)
        r=-w[K]-w[C]*w[A]/w[B]
        wedge=np.maximum(0,1/np.sqrt(2)-r/np.sqrt(1+r*r))/np.sqrt(8*np.pi)
        coeff=-w[E]*wedge-np.log(2)/(2*np.pi*w[B]*(1+r*r))
        g[C]=w[A]*coeff
        g[K]=w[B]*coeff
        g[A]=w[C]*coeff+w[D]*np.pi**2/(24*np.sqrt(2*np.pi)*(w[E]*w[B])**2)
        idx=[A,C,K]
        m[idx]=.9*m[idx]+.1*g[idx]
        v[idx]=.999*v[idx]+.001*g[idx]*g[idx]
        lr=eta(pos+i)
        w[idx]=(1-.001*lr)*w[idx]-lr*m[idx]/(np.sqrt(v[idx]/(1-.999**(pos+i+1)))+1e-8)
        nxt[:,i]=sim
    n=np.arange(len(z))
    a=nxt[n,h-1]
    assert (nxt[:,:,0,A][np.arange(24)<h[:,None]]>0).all()
    seq=np.stack([z,a],axis=1)
    idx=np.stack([order,1-order],1)
    states=seq[n[:,None],idx]
    forecast=boundary(states,pos[:,None]+h[:,None]*idx)
    ref=np.hstack((states[:,:,0,A],states[:,:,0,C],forecast[:,:,0],forecast[:,:,3]))
    np.testing.assert_allclose(ref,info[:,4:],rtol=1e-9,atol=1e-11)
    lower=np.maximum(np.max(states[:,:,0,A],axis=1),forecast[:,0,0])
    gap=forecast[:,1,0]-lower
    np.testing.assert_allclose(lower+.36*gap,info[:,3],rtol=1e-9,atol=1e-11)
    assert ((states[:,0,0,C]>0)&(states[:,1,0,C]<0)).all()
    print('Recomputed',len(z),'two-window forecasts at locked cuts. Max abs error',np.max(abs(ref-info[:,4:])))


def audit():
    s=load(ROOT/'screen.npz')
    b=load(ROOT/'blind.npz')
    v=load(ROOT/'trial.npz')
    f=load(ROOT/'forecast.npz')
    m=load(ROOT/'memory.npz')
    extra=load(ROOT/'budget.npz')
    p=s['p'][s['take']]
    windows(s['z'][s['take']],s['info'][s['take']])
    assert np.array_equal(s['late'][s['take']],s['info'][s['take'],1])
    for k in ('nw','tw','pw','late'):
        assert np.isfinite(v[k]).all()
    for i in (5,6):
        np.testing.assert_array_equal(v['force'][:,:,3],v['force'][:,:,i])
    for i in (7,8,9):
        np.testing.assert_allclose(v['force'][:,:,3,1:],v['force'][:,:,i,1:],rtol=1e-12,atol=1e-14)
    for i in (8,10):
        np.testing.assert_allclose(v['force'][:,:,3,0],v['force'][:,:,i,0],rtol=1e-10,atol=1e-13)
    print('Raw lag forces, L and K transfers, sign, phase and time-average controls agree on promised doses')
    checks=0
    for label,data,signs in [('native',v['nw'],p),('calendar',v['tw'],p),
                            ('paired',v['pw'],p),('late',v['late'][v['late'].any(axis=(1,2,3))],p),
                            ('blind',b['terminal'],s['p'][s['blind']]),('post-return',m['w'],p),
                            ('forecasts',f['end'],p),('single-site controls',extra['w'],p)]:
        active=[]
        for sign,models in zip(signs,data):
            marks=[]
            for w in models.reshape(-1,8):
                result=exact(w,int(sign))
                assert result==support(regions(w,int(sign)))
                assert bilateral(w)==(result==3)
                marks.append(result)
            active.append(marks)
        names=np.array(active).reshape(data.shape[:-1])
        checks+=names.size
        proxy=(data[...,A]<0)&(data[...,D]>0)
        miss=(names==3)!=proxy
        print(label,names.size,'support',np.bincount(names.ravel(),minlength=4),
              'A<0<D misses',miss.sum(),'Y among misses',(names[miss]==3).sum(),
              'same input signs among misses',((data[...,A]*data[...,B]>0)&miss).sum())
        if label=='paired':
            assert np.array_equal(names==3,v['pair'][:,:,:,[PAIR.index(k) for k in POS],9])
        if label=='forecasts':
            assert np.array_equal(names,f['samples'][:,0,:,-1])
        if label=='single-site controls':
            assert np.array_equal(names==3,extra['record'][...,9])
    print('Independent cone and closed-form support checks',checks)


def carry_replay():
    from memory import execute
    for file,act in [('memorypred','memorypred'),('memory','check')]:
        d=load(ROOT/(file+'.npz'))
        re=execute(act,0,2)
        for k,v in re.items():
            assert np.array_equal(v,d[k][:2]),(file,k)
        print('Memory replay exact',act,d['seed'][:2])


if __name__=='__main__':
    audit()
    carry_replay()
