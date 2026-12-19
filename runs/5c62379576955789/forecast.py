"""Which of two disagreeing continuation choices came from the increased V9 signal?"""
import sys
from time import process_time

import numpy as np
import torch

from az.field import unpack
from az import zoo
from lesson import evaluate
from signs import STEPS,resume,step,tangent
from tilt import association
from triples import COUNT,DEN,Results,answer,center,digest,file,groups,normal,score,stamp

AGE=4096


def weights_at(p):
    return unpack(p,16,10)


def advance(snapshot,seed):
    models={k:resume(snapshot,AGE) for k in ('V+','V-')}
    gen=torch.Generator().manual_seed(seed)
    for _ in range(STEPS):
        x=torch.randn((1024,10),generator=gen)
        t=torch.from_numpy(groups(x.numpy())[:,0]).float()
        y=x.sort(dim=1,stable=True).indices[:,-2]
        for k,v in models.items():
            step(v,x,y,t,k,1)
    return [zoo.snapshot(v) for v in models.values()]


def forecast(snapshot,train,prior,hold,dev):
    p=snapshot[0]
    w=weights_at(p)
    grad={}
    result=tangent(resume(snapshot,AGE),train,AGE,grad)
    a,_=evaluate(w,prior)
    for k in ('acc','choice9','Z9','Z10'):
        result['initial'+k]=a[k]
    x,t,_=hold
    ref=x.copy()
    ref[:,8]=0
    z=score(w,x)
    views={'native':z,'anchor':z-score(w,ref),'label':t[:,0]}
    for key,direction in grad.items():
        unit=direction/np.linalg.norm(direction)
        def shifted(e):
            return score(weights_at(p+e*unit),x)
        views[key]=shifted(.001)-shifted(-.001)
        if dev:
            def normalized(e):
                logits=center(score(weights_at(p+e*unit),train[0].numpy()))
                return np.mean((logits*train[1].numpy()).sum(1))/DEN[0]/np.sqrt(np.mean((logits**2).sum(1)))
            d=(normalized(1e-6)-normalized(-1e-6))/(2e-6)
            value=result['Adam'+key]/np.linalg.norm(direction)
            print('direction',key,d,value,abs(value-d))
            np.testing.assert_allclose(value,d,atol=5e-5)
    return result,views


def compare(values,views,snaps,hold):
    (a,c),(b,d)=[evaluate(weights_at(p[0]),hold) for p in snaps]
    for key in ('Z9','Z10','choice9','acc'):
        values['response'+key]=(a[key]-b[key])/2
    wrong=(c!=hold[2])&(d!=hold[2])
    changes=c!=d
    row=np.arange(len(c))
    for sub,mask in [('all',changes),('wrong',changes&wrong),('other',changes&~wrong)]:
        count=mask.sum()
        assert count>0
        values[sub+'Count']=count
        for key,v in views.items():
            gap=(v[row,c]-v[row,d])[mask]
            values[sub+key]=.5+.5*np.mean(np.sign(gap))
    return digest(c,d)


def summarize(rows):
    b=Results(len(rows))
    def get(key):
        return np.array([v[key] for v in rows])
    for k in rows[0]:
        cut={'responseZ9':.0002,'allV':.51,'wrongV':.51}.get(k)
        b.report('forecast.'+k,get(k),cut)
    for k in ('initialZ9','initialZ10','initialchoice9','initialacc','AdamV','AdamL'):
        association(b,k+'.laterResponse',get(k),get('responseZ9'),.4 if k=='initialZ9' else None)
    for sub in ('all','wrong'):
        for k in ('L','native','anchor','label'):
            b.report('forecast.'+sub+'.V-'+k,get(sub+'V')-get(sub+k))


def run(dev):
    g=1937920 if dev else 1931600
    def panel(seed,n):
        x=normal(seed,n)
        return x,groups(x,True),answer(x)
    prior=panel(g,32768)
    x=normal(g+1,32768)
    train=torch.from_numpy(x),torch.from_numpy(groups(x)[:,0])
    hold=panel(g+2,65536)
    print('forecast panels',g,g+1,g+2,digest(*prior),digest(*train),digest(*hold))
    rows=[]
    for i in range(1 if dev else COUNT):
        start=process_time()
        if dev:
            from triples import SAVE
            with np.load(SAVE/'split0.npz') as f:
                p=f['N4096']
        else:
            with np.load(file(i)) as f:
                p=f['N4096']
        seed=(1937923 if dev else 1931500)+i
        values,predictions=forecast(p,train,prior,hold,dev)
        print('forecast pending',i,seed,digest(p),digest(*predictions.values()))
        snaps=advance(p,seed)
        key=compare(values,predictions,snaps,hold)
        if i==0:
            print('forecast columns',*values)
        stamp(f'forecast {i} {digest(*snaps)} {key}',values.values())
        print('forecast_cpu',i,process_time()-start)
        rows.append(values)
    if not dev:
        summarize(rows)


if __name__=='__main__':
    run('dev' in sys.argv)
