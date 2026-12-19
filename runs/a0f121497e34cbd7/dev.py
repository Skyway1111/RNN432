"""Development only. Inspect instability, late winner candidates and paired effects."""
from spec import *
from experiments.gate_memory import reflect
from az.field import states

def survey():
    src=data(CACHE/'dev.npz')
    x=np.random.default_rng(DEV+987).normal(size=(2048,10))
    v,lag,step=reflect(x)
    for l,name in enumerate(ARMS):
        rows=[]
        for n,(p,q) in enumerate(zip(src['w'][:,l],src['ids'])):
            c,j,k,r=q
            if not np.isfinite(p).all():
                print('nonfinite',name,n,np.array(ACTIVE)[~np.isfinite(p).all(1)])
                continue
            w=unpack(p[-1])
            h,pr=states(w,x)
            dh=states(w,v)[0][-2]-h[-2]
            mv=np.mean((w.Wh[c]*dh)**2,axis=0)
            sel=mv.argmax()
            cp=forecast(w)[0]
            rows.append([sel==j,sel==k,sel==c,c==cp,w.Wh[c,c],
                         np.mean(pr.argmax(1)==x.argsort(1)[:,-2]),
                         np.sqrt(mv[j])/abs(w.Wi[c]),np.sqrt(mv[k])/abs(w.Wi[c]),abs(w.Wh).max()])
        print(name,len(rows),np.mean(rows,0).round(4))
if __name__=='__main__':
    survey()
