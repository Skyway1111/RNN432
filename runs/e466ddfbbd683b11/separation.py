"""Exploratory endpoint accounting between starts. No tuning or new model runs."""
import numpy as np

from study import CORE,N,key,load
from report import Boot,col,line
from score import cases


def exchange(b,forecast,stats,t,demand):
    order=np.argsort(-forecast,kind='stable')
    w=b.w[:,order]
    hi=np.clip(b.n//2-w.cumsum(1)+w,0,w)/(b.n//2)
    lo=w/(b.n//2)-hi
    s=col(stats,'S')[order]
    delta=(hi-lo)@s
    np.testing.assert_allclose(b.halves(forecast,col(stats,'S')),delta,atol=1e-14)
    print('Actual S in forecast halves',hi[0]@s,lo[0]@s)
    line('Observed S gap',delta)
    for label,scale in [('logit RMS',col(stats,'scale')),('raw',np.ones(b.n))]:
        x=(t/scale[:,None])[order]
        y=(demand/scale[:,None])[order]
        # C_ij is fraction strict with signal from i and demand from j.
        c=np.stack([(u>y+1.e-13).mean(1) for u in x])
        np.testing.assert_array_equal(c.diagonal(),s)
        gap=((hi@(c-c.T))*lo).sum(1)
        print(label,'T_hi/D_lo, T_lo/D_hi',hi[0]@c@lo[0],lo[0]@c@hi[0])
        line(label+' T contribution',.5*(delta+gap))
        line(label+' demand contribution',.5*(delta-gap))
    return delta


def main():
    print('Exploratory split by archived S forecast per width. Positive failure term means fewer failures.')
    scores,models=load('scores'),load('primary')
    b=Boot(N,1791000)
    c=cases('P')
    gaps=[]
    for d in CORE:
        q=key(d)
        print('d',d)
        truth=scores[q+'actual']
        forecast=col(scores[q+'forecast'],'S')
        def contrast(x):
            return b.halves(forecast,x)
        for name in ('fork','actual'):
            s=scores[q+name]
            a,fl,pair,full=[col(s,k) for k in ('acc','flip','pair','S')]
            for label,v in [('S',full),('accuracy',a),('last sign',fl-1),
                            ('offset',pair-fl),('third',full-pair)]:
                line(name+' '+label,contrast(v))
        td=np.stack([c.geometry(c.forward(w)[0])[1:3] for w in models[q+'base'][:,4]])
        gaps.append(exchange(b,forecast,truth,td[:,0],td[:,1]))
    line('Mean observed S gap over widths',np.mean(gaps,axis=0))


if __name__=='__main__':
    main()
