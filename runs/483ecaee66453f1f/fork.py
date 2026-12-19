"""Exploratory transplant between corresponding N and lagL first visits, with fresh futures."""
import sys

import numpy as np

from model import A,B,C,K,L,D,ROOT,WORK,parallel,variant
from record import first,eta,entries
from study import load,save,combine,digest
from stats import row,decision,decisions,quantile,changed

NAMES=('native','weight','mom','joint','sameC','sameK','reflect','low','high')


def predict():
    q=load(ROOT/'episodes.npz')
    s=load(ROOT/'screen.npz')
    ix,stream,arm,order,age,*_=q['meta'].T
    idx=[{(ix[i],stream[i]):i for i in np.flatnonzero((order==1)&(arm==j))} for j in range(2)]
    match=sorted(idx[0].keys()&idx[1].keys())
    keys=np.array(match)
    loc=np.array([[d[k] for d in idx] for k in match])
    state=q['state'][loc]
    time=age[loc]
    full=np.repeat(state[:,:,None],len(NAMES),axis=2)
    delta=state[:,::-1,0,L]-state[:,:,0,L]
    full[:,:,1,0,L]=state[:,::-1,0,L]
    full[:,:,2,1:,L]=state[:,::-1,1:,L]
    full[:,:,3,:,L]=state[:,::-1,:,L]
    full[:,:,4,0,C]+=delta
    full[:,:,5,0,K]+=delta
    full[:,:,6,0,L]-=delta
    full[:,:,7,0,L]=.75
    full[:,:,8,0,L]=1.25
    w,m,v=full.transpose(3,4,0,1,2)
    l=w[L]
    q=np.where(l<=-1,-(np.hypot(1,l)+l),np.where(l<=0,np.hypot(1,l)-np.sqrt(2)+(np.sqrt(2)-1)*l,
               (np.sqrt(2)-1)*(l-1)))/(4*np.sqrt(2*np.pi))
    g=-w[D]*q+w[C]*np.log(2)/(2*np.pi*w[B])
    lr=eta(time)[:,:,None]
    scale=np.sqrt((.999*v[A]+.001*g*g)/(1-.999**(time[:,:,None]+1)))+1e-8
    a=(1-.001*lr)*w[A]-lr*(.9*m[A]+.1*g)/scale
    return dict(state=full,age=time,seed=s['seed'][s['take']][keys[:,0]],index=keys[:,0],
                p=s['p'][s['take']][keys[:,0]],stream=keys[:,1],nextA=a)


def execute(job):
    seed,stream,age,s=job
    arms=[]
    for stage in (150,151):
        xy=np.random.default_rng([int(seed),stage,int(stream)]).standard_normal((512,2,1024))
        w=np.empty((2,len(NAMES),8))
        obs=np.empty((2,len(NAMES),6))
        for j,t in enumerate(age):
            for k,u in enumerate(s[j]):
                path=variant(u,int(t),xy)[0]
                y=path[:,0]
                neg=y[:,A]<0
                w[j,k]=y[-1]
                obs[j,k]=[y[1,A],first(~neg),neg[:64].all(),len(entries(neg)[0]),
                          first(neg&(y[:,D]>0)),y[63,A]]
        arms.append(dict(w=w,summary=obs))
    return combine(arms)


def run(q,lo,hi):
    mask=(q['index']>=lo)&(q['index']<hi)
    keys=('seed','stream','age','state')
    jobs=zip(*(q[k][mask] for k in keys))
    return dict(seed=q['seed'][mask],**combine(parallel(execute,jobs)))


def report():
    from audit import bilateral
    q=load(ROOT/'forkpred.npz')
    v=load(ROOT/'fork.npz')
    print('\nExploratory N/lagL first-entry weight exchange, stage 150/151',digest(q),digest(v))
    regen=predict()
    for k in q:
        np.testing.assert_array_equal(q[k],regen[k])
    n=len(v['seed'])
    starts=q['index'][:n]
    np.testing.assert_array_equal(v['seed'],q['seed'][:n])
    part=run(q,0,2)
    for k,x in part.items():
        np.testing.assert_array_equal(x,v[k][:len(x)])
    print('Pre-step and real replay exact. First pairs, starts, simultaneous clock',
          n,len(np.unique(starts)),(np.diff(q['age'][:n],axis=1)==0).sum())
    w=v['w']
    p=q['p'][:n]
    scores=decision(w,p)
    exact=np.array([bilateral(x) for x in w.reshape(-1,8)]).reshape(w.shape[:-1])
    np.testing.assert_array_equal(exact,scores[...,0])
    print('Exact additional support checks',exact.size)
    delta=q['state'][:n,0,1,0,L]-q['state'][:n,0,0,0,L]
    quantile('Absolute L shift',abs(delta))
    obs=v['summary']
    def stat(name,u):
        idx=np.unique(starts,return_inverse=True)[1]
        z=u.reshape(n,-1).mean(1)
        return row(name,np.bincount(idx,weights=z),den=np.bincount(idx))
    for j,name in enumerate(('N','lagL')):
        print(name,'base visits. No further lag edit. Batches shared across input states and all arms.')
        decisions(NAMES,scores[:,:,j])
        print('arm predicted vs observed P(still negative next), sign accuracy, MAE, through64, count, joint')
        for k,arm in enumerate(NAMES):
            a=q['nextA'][:n,None,j,k]
            b=obs[:,:,j,k,0]
            c=obs[:,:,j,k]
            print(arm,np.round([(a<0).mean(),(b<0).mean(),(a*b>0).mean(),abs(a-b).mean(),
                                 c[:,:,2].mean(),c[:,:,3].mean(),(c[:,:,4]<=512).mean()],6))
        for k in range(1,len(NAMES)):
            stat(name+' '+NAMES[k]+'−base sustained',obs[:,:,j,k,2]-obs[:,:,j,0,2])
            stat(name+' '+NAMES[k]+'−base Y',scores[:,:,j,k,0]-scores[:,:,j,0,0])
        for k in (1,2):
            stat(name+' weight−base acc'+str(k-1),scores[:,:,j,1,k]-scores[:,:,j,0,k])
        for k in (4,5,6):
            stat(name+' weight−'+NAMES[k]+' sustained',obs[:,:,j,1,2]-obs[:,:,j,k,2])
        stat(name+' weight−sameC Y',scores[:,:,j,1,0]-scores[:,:,j,4,0])
        stat(name+' weight−sameC repeat',(obs[:,:,j,1,3]>1).astype(float)-(obs[:,:,j,4,3]>1))
        stat(name+' high−low sustained',obs[:,:,j,8,2]-obs[:,:,j,7,2])
        stat(name+' high−low still negative next',
             (obs[:,:,j,8,0]<0).astype(float)-(obs[:,:,j,7,0]<0))
        changed(w[:,:,j,0],w[:,:,j,1],p)
        print('Per future sustained and Y base vs weight')
        for k in (0,1):
            print(k,obs[:,k,j,:,2].mean(0)[:2],scores[:,k,j,:,0].mean(0)[:2])


if __name__=='__main__':
    arg=sys.argv[1:]
    if arg[0]=='predict':
        save(ROOT/'forkpred.npz',predict())
    elif arg[0]=='report':
        report()
    elif arg[0]=='pack':
        chunks=[load(WORK/('fork'+k+'.npz')) for k in arg[1:]]
        save(ROOT/'fork.npz',{k:np.concatenate([u[k] for u in chunks]) for k in chunks[0]})
    else:
        save(WORK/f'fork{arg[0]}.npz',run(load(ROOT/'forkpred.npz'),int(arg[0]),int(arg[1])))
