"""Development diagnostic of antithetic leading pairs."""
import numpy as np
from sensitivity import labels,features,area,TMP,dev

def report(z):
    tab=z['tab'].copy()
    x=features(tab)
    i,j,k=tab[:,10:13].astype(int).T
    h=np.arange(len(tab))
    y=z['y'][...,:3].sum(-1)
    tab[h,i],tab[h,j]=tab[h,j],tab[h,i]
    tab[:,[10,11]]=tab[:,[11,10]]
    w=dev(6)
    swapped=[]
    for a in np.array_split(tab,40):
        q,raw,t=area.solve(w,a,64_000_000,4,True)
        assert (q[...,2]==len(a)).all()
        swapped.append(raw.reshape(-1,len(a),4).transpose(1,0,2))
    v=np.concatenate(swapped)
    b=v[...,:3].sum(-1)
    print('overall mean squared disagreement',np.mean((y-b)**2),'var',np.mean(y.var(0)))
    for tag in ('gap','d','r','reld','ratio','b','u','z'):
        f=x[tag]
        print(tag,'cuts',np.round(np.quantile(f,np.arange(.1,1,.1)),3))
        q=np.digitize(f,np.quantile(f,np.arange(.1,1,.1)))
        v=[]
        for t in range(10):
            m=q==t
            u=y[m].reshape(-1,6,2,6)
            h=b[m].reshape(-1,6,2,6)
            rates=[]
            for a0,a1 in zip(u.transpose(2,0,1,3),h.transpose(2,0,1,3)):
                mean=(a0+a1)/2
                rates.append([a0.mean(),a0.var(0).mean(),2*mean.var(0).mean()/a0.var(0).mean(),
                            2*(mean-mean.mean(2,keepdims=True)).var(0).mean()/(a0-a0.mean(2,keepdims=True)).var(0).mean()])
            v.append(np.ravel(rates))
        print(np.array(v).round(3))
    np.save(TMP/'swapped.npy',b)
if __name__=='__main__': report(np.load(TMP/'dev_latest.npz'))
