"""Post-main sensitivity. Preserve the uncalibrated forecast as the scored prediction."""
import numpy as np
from sim import load, CONTRAST
from study import methods,CURVES
from inference import means,fmt,draws
from analysis import ys,side


def uncertainty():
    z=load('trainU')
    f=load('predU')
    zn=methods('U','train')
    fn=methods('U','pred')
    print('Post-main paired time checks and uncertainty on absolute aggregate errors')
    a=[]
    for t in [1024,2048,4096,16384]:
        y=ys(z,zn,t)
        p=ys(f,fn,min(t,4096))
        a.append(y[:,[zn.index(k) for k in CURVES]]-p[:,[fn.index(k) for k in CURVES]])
        print('horizon',t)
        d={k:y[:,zn.index(k)] for k in CURVES}
        means(**{'P24/1 − age spread':d['P24/1']-d['P24/1536'],
                 'P24/1 − raw spread':d['P24/1']-d['P24/u1536'],
                 'N1 − age spread':d['N1']-d['N1536'],'N1 − N':d['N1']-d['N'],
                 'Nu1 − N':d['Nu1']-d['N']})
    x=np.stack(a,1)
    delta=x-x.mean(0)
    err=abs(draws(len(x))@delta.reshape(len(x),-1)).reshape(-1,4,len(CURVES))
    for name,m in [('early',slice(0,3)),('warm',slice(3,4))]:
        bound=np.quantile(err[:,m,:].mean((1,2)),.95)
        point=abs(x[:,m,:].mean(0)).mean()
        print('centered bootstrap L1 radius',name,bound,'conservative interval',
              fmt([point,max(0.,point-bound),point+bound]))


def noise(g):
    f=load('pred'+g)
    a=load('train'+g)
    b=load('rep'+g)
    n=len(b['seed'])
    assert np.array_equal(a['seed'][:n],b['seed'])
    p=(side(f,methods(g,'pred'),g,4096)[:n]==3)@CONTRAST
    y=(side(a,methods(g,'train'),g,16384)[:n]==3)@CONTRAST
    v=(side(b,methods(g,'rep'),g,16384)==3)@CONTRAST
    print('Two-stream projected signal and noise',g,n)
    means(conditional_signal=y*v,training_noise=.5*(y-v)**2,error_vs_mean=(p-y)*(p-v),
          signal_gain=y*v-(p-y)*(p-v),stage2_signed_change=np.sign(p)*(v-y))
    print('raw forecast − target mean risk includes cross products and can estimate below zero')
    # Each multiplier is fitted to the original stream on opposite-parity rows.
    def risks(w):
        risk=0.
        scales=[]
        for h in [0,1]:
            train=np.arange(n)%2==h
            wtrain=w[:,train]
            slope=(wtrain@(p[train]*y[train]))/(wtrain@(p[train]**2))
            test=~train
            res=v[test]-slope[:,None]*p[test]
            scales.append(slope)
            risk=risk+(w[:,test]*res**2).sum(1)
        return np.stack([*scales,risk,w@(v**2)-risk,w@((p-v)**2)-risk],axis=1)
    point=risks(np.full((1,n),1/n))[0]
    samples=risks(draws(n))
    for key,est,interval in zip(['slope A','slope B','stage2 risk','stage2 gain vs zero','stage2 gain vs raw'],
                                point,np.quantile(samples,[.025,.975],axis=0).T):
        print(key,fmt([est,*interval]))


def report():
    uncertainty()
    for g in 'NLV': noise(g)


if __name__=='__main__': report()
