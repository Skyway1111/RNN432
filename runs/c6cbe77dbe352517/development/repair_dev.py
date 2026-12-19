"""Archive-only dose exploration for targeted angular repairs."""
import numpy as np
from assay import archive, Panel
from features import Frame, same_arc
from phase import F,K,forward,length,matched


def turn(q,U,goal,f):
    z=(q@U).reshape(len(q),3,2)
    score=F[goal].reshape(z.shape)
    a=z[:,:,0]+1j*z[:,:,1]
    y=score[:,:,0]+1j*score[:,:,1]
    change=np.angle(y*a.conj())
    new=a*np.exp(1j*f*change)
    return (np.stack([new.real,new.imag],axis=2)-z).reshape(len(q),6)@U.T


def test(w,b,p,i):
    g=Frame(w,b,1879908+i)
    q=g.read(forward(w,p.x[:,:K]))
    act=lambda d,tail=p.x[:,K:],clip=False:forward(w,tail,np.maximum(g.write(q+d),0 if clip else -np.inf))@w[2].T
    base=act(0)
    c=base.argmax(1)
    A,B=g.V[:,:6],g.V[:,6:]
    h=act(0,p.high).argmax(1)==p.a
    l=act(0,p.low).argmax(1)==p.b
    fields={}
    mask=base.copy()
    reject=(np.arange(7)[None]!=p.a[:,None])&(np.arange(7)[None]!=p.b[:,None])
    mask[:,:K][reject]=-np.inf
    fields["base"]=np.array([(c==p.y).mean(),(mask.argmax(1)==p.y).mean(),h.mean(),l.mean()])
    for f in [.025,.05,.1,.2,.3,.5,.75,1]:
        da,db=turn(q,A,p.a,f),turn(q,B,p.b,f)
        ga=same_arc(q,A,F[p.a]@A.T,da)
        gb=same_arc(q,B,F[p.b]@B.T,db)
        for key,dx in [('phase',da+db),('direction',ga+gb),('reverse',turn(q,A,p.a,-f)+turn(q,B,p.b,-f))]:
            r=act(dx).argmax(1)
            fields[key+str(f)]=np.array([(r==p.y).mean(),(act(dx,clip=True).argmax(1)==p.y).mean(),
                             (act(dx,p.high).argmax(1)==p.a).mean(),(act(dx,p.low).argmax(1)==p.b).mean(),
                             (r[c!=p.y]==p.y[c!=p.y]).mean(),(r[c==p.y]!=p.y[c==p.y]).mean()])
        if f in (.1,.3,1):
            for key,dx in (('onlyA',da),('onlyB',db)):
                fields[key+str(f)]=np.array([(act(dx).argmax(1)==p.y).mean(),(act(dx,p.high).argmax(1)==p.a).mean(),
                                                (act(dx,p.low).argmax(1)==p.b).mean()])
    return fields


if __name__=='__main__':
    b=np.random.default_rng(1879900).normal(size=(32768,10))
    p=Panel(8192,1879901,1879902,1879903)
    print("baseline iid masked paired-H paired-L. Treatments iid clipped paired-H paired-L corrected damage")
    for step in (16384,2**20):
        s=[test(archive(i,step),b,p,i) for i in range(5)]
        for arm in s[0]:
            values=np.stack([row[arm] for row in s])
            print(step,f"{arm:16}",np.round(values.mean(0),4),np.round(values[:,0],3))
