"""Which training responses last? Evaluate the locked effects."""
import sys
from pathlib import Path
import numpy as np
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paired_ci import Votes
from registered import KEYS,seal,ROOT,D,TAPS
def data(pilot):
    if pilot:return [dict(np.load(p)) for p in sorted((ROOT/'pilot').glob('*.npz'))]
    assert seal('f')==(D/'lock').read_text()
    assert all((D/f'o{i}.npz').exists() for i in KEYS)
    rows=[]
    for i in KEYS:
        x=dict(np.load(D/f'f{i}.npz'))
        y=dict(np.load(D/f'o{i}.npz'))
        assert x['site']==y['site'] and x['seed']==y['seed']==i
        rows.append(x|y)
    print('forecast',seal('f'),'outcome',seal('o'))
    return rows
def score(rows):
    n=len(rows)
    ci=Votes(n,3440002)
    sites=np.array([int(k['site']) for k in rows])
    target=lambda w:w[np.arange(n),:,:,sites]
    obs=np.stack([b['obs'] for b in rows])
    z=obs[:,:,:,0,0]-obs[:,:,:,1,0]
    t=target(z)
    names=['full','nomom','flat','diag','direct','persist','zero']
    p={k:np.stack([d[k] for d in rows]) for k in names[:5]}
    p['persist']=np.repeat(z[:,:1],len(TAPS),axis=1)
    p['zero']=np.zeros_like(z)
    np.testing.assert_allclose(p['full'][:,0],z[:,0],atol=1.e-12)
    pred={k:target(q) for k,q in p.items()}
    print('n',n,'eigenvalue span of maximum',min(d['eig'][0] for d in rows),max(d['eig'][0] for d in rows))
    print('order F I Z O D B mF mI (m,v)F (m,v)I wF wI')
    for j,age in enumerate(TAPS):
        h=t[:,j]
        f,i,r,o,d,b=h[:,:6].T
        print('age',age,'mean x1000',np.round(h.mean(0)*1.e3,6),'positive',(h>0).sum(0),'wins F>I',(f>i).sum())
        label=str(age)+' '
        if age==0:continue
        ci.mean(label+'F-I',f-i,lo=0 if age==64 else None)
        ci.mean(label+'F>0',f>0,lo=.75 if age==64 else None)
        ci.mean(label+'F>I',f>i)
        ci.mean(label+'F-Z',f-r)
        ci.ratio(label+'F retention',f,t[:,0,0],{64:.18,1024:-.3}.get(age),{64:.75,256:.45,1024:.3}.get(age))
        zt=z[:,j,:2]
        pt=h[:,:2]
        ve={k:(a[:,j,:2]-zt)**2 for k,a in p.items()}
        se={k:(a[:,j,:2]-pt)**2 for k,a in pred.items()}
        ci.ratio(label+'full weight',ve['full'],ve['zero'],lo=.55 if age==1024 else None)
        ci.ratio(label+'full target',se['full'],se['zero'],lo=.55 if age==1024 else None,hi={16:.15,64:.55}.get(age))
        for metric,err in [('432',ve),('target',se)]:
            print(label,metric,names, np.array([a.mean()/err['zero'].mean() for a in err.values()]).round(6))
        ci.ratio(label+'vs no momentum 432',ve['full'],ve['nomom'],hi=.85 if age==4 else None)
        for name,cut in [('persist',.55),('diag',.75)]:
            ci.ratio(label+'target vs '+name,se['full'],se[name],hi=cut if age==64 else None)
        for k,name in [(d,'D'),(b,'B'),(o,'O')]:
            idx=dict(D=4,B=5,O=3)[name]
            ci.ratio(label+name+' retention',k,t[:,0,idx],lo=.4 if age==1024 else None)
        ci.mean(label+'D>0>B',(d>0)&(b<0),lo=.85 if age==1024 else None)
        ci.ratio(label+'I/D',i,d,-.2 if age==1024 else None,.2 if age==1024 else None)
        err=(i-d-b)**2
        ci.ratio(label+'cancellation/D',err,d**2,hi=.05 if age==1024 else None)
        ci.show(label+'cancellation/I RMS',np.sqrt(ci.pool(err)/ci.pool(i*i)),lo=.15 if age==1024 else None)
        constant=(i.sum()-i)/(n-1)
        ci.ratio(label+'cancellation vs fitted',err,(constant-i)**2)
        q=z[:,j].copy();q[np.arange(n),:,sites]=0
        ci.ratio(label+'other 431 residual/I',(q[:,1]-q[:,4]-q[:,5])**2,q[:,1]**2)
        cue=h[:,:2]-h[:,8:10]
        ci.ratio(label+'moments target',(cue-h[:,10:12])**2,cue**2,lo=.30 if age==256 else None,hi=.15 if age==4 else None)
        zc=zt-z[:,j,8:10]
        ci.ratio(label+'moments 432',(zc-z[:,j,10:12])**2,zc**2)
        ci.ratio(label+'m only vs m,v target',(h[:,:2]-h[:,6:8])**2,cue**2)
        ci.ratio(label+'m only vs m,v all',(zt-z[:,j,6:8])**2,zc**2)
        ci.ratio(label+'moment share target',cue**2,pt**2)
        ci.ratio(label+'moment share 432',zc**2,zt**2)
    ci.tally()
if __name__=='__main__':score(data('pilot' in sys.argv))
