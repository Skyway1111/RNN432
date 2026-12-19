"""Fresh residual fits after freezing the cheaper multi-input score as well as all pairs."""
from time import process_time
import sys

import numpy as np

from az import zoo
from choice import Design, LABELS, choices, features, fit, match, path, pin, scores, stats
from tilt import moments,vector
from triples import FIT,Results,answer,digest,normal,stamp,weights


def pilot(w):
    x=normal(1937910,8192)
    p,_=Design(x,'Wide',0.).fit(choices(w,x),46,2e-6,0)
    x=normal(1937911,8192)
    z=scores(x,'Wide',0,p)
    return {'P':p,**{k:fit(z,features(x,k),choices(w,x))[0] for k in ('T','C')}}


def panel(seed,n):
    x=normal(seed,n)
    data={k:features(x,k) for k in ('T','C','W')}
    print('challenge panel',seed,n,digest(x,*data.values()))
    return x,data


def trial(i,w,coeff,data,gram):
    def base(x,d):
        return scores(x,'Wide',0,coeff['P'])+d['C']@coeff['C']
    (x,f),(cal,a),(test,b)=data
    y = choices(w,x)
    z = base(x,f)
    adj={}
    for tag in ('T','W'):
        adj[tag],log=fit(z,f[tag],y)
        print('challenge fit',i,tag,digest(adj[tag]),*log)
    prev = base(cal,a)
    target=(prev+a['T']@adj['T']).argmax(1)
    truth=answer(cal)
    correct=choices(w,cal)==truth
    order=pin(cal)
    old = base(test,b)
    preds={'C':old,'CT':old+b['T']@adj['T'],'CW':old+b['W']@adj['W'],
           'CTold':old+b['T']@coeff['T']}
    for key,p,select in [('C',prev,slice(None)),('CW',prev+a['W']@adj['W'],slice(None)),
                         ('Cf',prev,correct)]:
        u=match(p[select],order[select],truth[select],target[select])
        q=(p[select]+u*order[select]).argmax(1)
        print('challenge match',i,key,u, np.mean(q!=truth[select]),np.mean(target[select]!=truth[select]))
        preds['Cf' if key=='Cf' else key+'m']=preds['C' if key=='Cf' else key]+u*pin(test)
    true=answer(test)
    y=choices(w,test)
    q={k:r.argmax(1) for k,r in preds.items()}
    print('challenge judgments',i,digest(*w),digest(coeff['P'],coeff['C']),digest(true,y,*q.values()))
    out={'tilt':vector(adj['T'],*gram)[-1]}
    for key,r in q.items():
        out.update({key+'.'+j:m for j,m in zip(LABELS,stats(y,true,r))})
        both=(y!=true)&(r!=true)&(q['CT']!=true)
        ok=(q['CT']==y)
        win=np.sum(both&ok&(r!=y))
        loss=np.sum(both&(~ok)&(r==y))
        print('challenge wrong2',i,key,win,loss)
        out[key+'.net']=(win-loss)/len(y)
    return out


def run(dev):
    g,n=(1937912,8192) if dev else (1931400,65536)
    panels=[panel(seed,n) for seed in range(g,g+3)]
    gram=moments()
    rows=[]
    for i in range(1 if dev else FIT):
        start=process_time()
        w=zoo.checkpoint(0,2**22) if dev else weights(i,'N4096')
        if dev:
            coeff=pilot(w)
        else:
            with np.load(path(i,4096,'')) as f:
                coeff=dict(f)
        v=trial(i,w,coeff,panels,gram)
        if i==0:
            print('challenge columns',*v)
        stamp(f'challenge {i}',v.values())
        print('challenge_cpu',i,process_time()-start)
        rows.append(v)
    b=Results(len(rows))
    def get(k):
        return np.array([r[k] for r in rows])
    for k in rows[0]:
        b.report('after.'+k,get(k),.001 if k=='C.net' else None)
    for key in ('C','CW','Cm','CWm','Cf','CTold'):
        for metric in LABELS:
            bound={('C','A'):.002,('Cm','R'):.003,('CW','A'):.001}.get((key,metric))
            b.report('after.CT-'+key+'.'+metric,get('CT.'+metric)-get(key+'.'+metric),bound)


if __name__=='__main__':
    run('dev' in sys.argv)
