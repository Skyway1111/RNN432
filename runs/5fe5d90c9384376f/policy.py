"""Evaluate the forecast as a pre-training choice of site coupling on consecutive starts."""
import numpy as np
from analysis import idx, side, frame
from geometry import regions,mass,measures
from inference import means,showrow
from sim import load, supports, CONTRAST
from study import methods


def table(tag,t):
    f=load('predU')
    z=load(tag+'U')
    fn=methods('U','pred')
    zn=methods('U',tag)
    n=len(z['seed'])
    native=z['snaps'][:,frame(t),-1]
    for name in ['N','L','V']:
        w=z['snaps'][:,frame(t),idx(zn,name)]
        y=np.concatenate([w,native[:,None,:]],axis=1)
        m=np.stack([mass(regions(a)) for a in y.reshape(-1,10)]).reshape(n,5,2,3)
        metric=measures(m)
        values=np.stack([(supports(y)==3).astype(float),
                         *[metric[k] for k in ['correct','wrong','acc0','acc1','useful']]],axis=2)
        labels=['Y','correct','wrong','acc0','acc1','useful']
        a=values[:,[0,3]].mean(1)
        b=values[:,[1,2]].mean(1)
        forecast=(side(f,fn,name,4096)[:n]==3)@CONTRAST
        selective=forecast!=0
        other=(a+b)/2
        choose=np.where((forecast>0)[:,None],a,np.where((forecast<0)[:,None],b,other))
        switched=np.where(selective[:,None],choose,values[:,4])
        print('POLICY',name,tag,t,'change training n / total',int(selective.sum()),n)
        print(' ',*labels)
        for label,v in [('native',values[:,4]),('Same',a),('Cross',b),('random',other),('forced',choose),('selective',switched)]:
            showrow(label,v.mean(0))
        for label,x in [('forced vs random',choose-other),('forced vs native',choose-values[:,4]),
                        ('selective vs native',switched-values[:,4]),('forced vs Same',choose-a),('forced vs Cross',choose-b)]:
            print(label)
            means(**{k:v for k,v in zip(labels,x.T)})


def policy():
    table('train',16384)
    table('rep',16384)
    table('rep',32768)


if __name__=='__main__': policy()
