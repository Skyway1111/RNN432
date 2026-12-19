"""Independent panel check of which changed answers are predicted by policy selection."""
import sys
import numpy as np

from engine import ROOT
from paired import SIZES
from paired_report import design
from regional import strata
from report import Boot
from study import load,digest

NAMES='change fix break wrong_both wrong_agree pred_change joint change8 fix8 break8 change16 fix16 break16'.split()


def winners(c,w):
    z,_,_,_=c.forward(w)
    gap,_,_,support=c.geometry(z)
    joint=((gap>0)&(gap/2+support>0)).all(0)
    return z.argmax(2),joint,joint.reshape(3,2,2,-1)[2].all(1)


def compare(c,base,observed,prior,estimate):
    a,b,f,g=(r[0] for r in (base,observed,prior,estimate))
    changed=a!=b
    fix=(b==c.win)&changed
    loss=(a==c.win)&changed
    row=[changed.mean(),fix.mean(),loss.mean(),((~fix)&(~loss)&changed).mean(),
         ((b!=c.win)&(g==b)).mean(),(f!=g).mean(),((f==a)&(g==b)&changed).mean()]
    for u,v in zip(base[1:],observed[1:]):
        row.extend([(u!=v).mean(),(~u&v).mean(),(u&~v).mean()])
    return row


def score(n):
    out={}
    c=strata(1790410,512)
    a=load('predict')
    a.update(load('test'))
    for d,count in SIZES.items():
        x=design(a,d)
        batch=[]
        for i in range(min(n,count)):
            q=x['choose'][i,:2]
            w=x['actual'][i]
            e=x['pred'][i]
            base,prior=winners(c,w[0]),winners(c,e[0])
            batch.append([compare(c,base,winners(c,w[j]),prior,winners(c,e[j])) for j in q])
        out[str(d)]=np.asarray(batch)
    return out


def report(c):
    print('Additional independent magnitude panel PCG64 1790410. Candidate policies remain frozen.')
    print(*NAMES)
    for d,n in SIZES.items():
        b=Boot(n,1791015+(d==16))
        for i,objective in enumerate(('S','S16')):
            p=f'd{d} {objective} '
            v=c[str(d)][:,i]
            print(p,*np.round(v.mean(0),7))
            b.report(p+'ordinary accuracy change',v[:,1]-v[:,2])
            b.report(p+'S change',v[:,8]-v[:,9])
            b.report(p+'S16 change',v[:,11]-v[:,12])
            b.ratio(p+'both answers match when actually changed',v[:,6],v[:,0])
            b.ratio(p+'both answers match when predicted change',v[:,6],v[:,5])
            b.ratio(p+'fix on changed decisions',v[:,1],v[:,0])
            b.ratio(p+'damage on changed decisions',v[:,2],v[:,0])


if __name__=='__main__':
    if sys.argv[1]=='run':
        c=score(max(SIZES.values()))
        np.savez_compressed(ROOT/'choices.npz',**c)
        print('choices',digest(c))
    elif sys.argv[1]=='pilot':
        print('first choices shapes',{k:v.shape for k,v in score(1).items()})
    else:
        report(load('choices'))

