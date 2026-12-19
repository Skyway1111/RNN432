"""Supplement. Score all fixed waits on the same selected states, regardless of actual C."""
import sys

import numpy as np

from geometry import regions,summary
from model import A,B,C,D,E,ROOT,WORK,evolve,rng,parallel,table,pulse,variant
from record import boundary
from study import load,combine,save,digest
from stats import row,cond,quantile


def predict(job):
    seed,t,s,d,p=job
    # Regenerate only the first 24 of the already locked sector innovations.
    z=np.stack([evolve(s,t,24,rng(seed,10+rep)) for rep in range(24)])
    scores=boundary(z,t+np.arange(25))
    valid=z[:,:,0,A]<d
    signs=np.stack([z[:,:,0,C]>0,z[:,:,1,C]<0,valid],axis=-1)
    predicted=np.concatenate((np.logical_and(d>scores,valid[:,:,None]),signs),2).mean(0)
    return dict(seed=seed,risk=predicted)


def outcomes(job):
    seed,t,s,d,p=job
    rows=[]
    for stage in (1,2):
        xy=rng(seed,stage).standard_normal((512,2,1024))
        u=variant(s,t,xy[:24])[0]
        scores=boundary(u,t+np.arange(25))
        arms=[]
        for wait in range(25):
            path,_=pulse(u[wait],t+wait,xy[wait:],d)
            outcome=summary(regions(path[-1,0],p))
            arms.append(np.r_[np.all(path[:65,0,A]<0),outcome[:5]])
        rows.append(dict(truth=np.array(arms),threshold=scores,c=u[:,0,C],mc=u[:,1,C]))
    return dict(seed=seed,**combine(rows))


def generate(action,n,root):
    s=load(root/'screen.npz')
    jobs=[(int(s['seed'][k]),int(s['stop'][k]),s['z'][k],s['info'][k,3],int(s['p'][k]))
          for k in np.flatnonzero(s['take'])[:n]]
    table()
    return combine(parallel(predict if action=='clockpred' else outcomes,jobs))


def report(root):
    s=load(root/'screen.npz')
    v=load(root/'trial.npz')
    z=load(root/'clock.npz')
    pr=load(root/'clockpred.npz')
    n=len(z['seed'])
    assert np.array_equal(z['seed'],v['seed'][:n])
    assert np.array_equal(z['seed'],pr['seed'][:n])
    print('\nP7 all preselected clocks',n,digest(pr),digest(z))
    info=s['info'][s['take']][:n]
    late=info[:,1].astype(bool)
    r=np.where(late,info[:,2],0).astype(int)
    o=np.where(late,0,info[:,2]).astype(int)
    x=z['truth']
    pick=lambda data,index:data[np.arange(n),:,index]
    for j,idx in enumerate([r,o]):
        locked=load(root/'forecast.npz')['onset'][:n,:,j]
        threshold=boundary(locked,info[:,None,0]+idx[:,None])
        expect=(info[:,None,3]>np.maximum(threshold[...,0],locked[:,:,0,A])).mean(1)
        np.testing.assert_array_equal(pr['risk'][np.arange(n),idx,0],expect)
        y=pick(x,idx)
        np.testing.assert_array_equal(y[:,:,0],v['te'][:n,:,j,2])
        ref=np.array([[summary(regions(w,int(p)))[0] for w in arms] for p,arms in zip(s["p"][s["take"]][:n],v["tw"][:n,:,j,0])])
        np.testing.assert_array_equal(y[:,:,1],ref)
    print('Grid includes exact two S arms. Means by wait, all starts and orders')
    print('h A64 Y P(A64) Y earlyR Y lateR acc0 acc1')
    for j in range(25):
        print(j,*np.round([x[:,:,j,0].mean(),x[:,:,j,1].mean(),pr['risk'][:,j,0].mean(),
                            x[~late,:,j,1].mean(),x[late,:,j,1].mean(),
                            x[:,:,j,2].mean(),x[:,:,j,3].mean()],5))
    y=x[:,:,:,1]
    yr=pick(y,r)
    fixed=y.mean((0,1)).argmax()
    by_sign=np.array([y[late==j].mean((0,1)).argmax() for j in (0,1)])
    simple=by_sign[late.astype(int)]
    print('optimistic best fixed, by cut sign',fixed,by_sign)
    row('P7 R−best fixed',yr-y[:,:,fixed],'>.05')
    row('P7 R−best by cut sign',yr-pick(y,simple),'abs<.15')
    cond('R gap over best fixed | late',yr-y[:,:,fixed],late[:,None])
    print('R wait n, mean and fixed choices by order')
    for direction in (0,1):
        quantile('wait',r[late==direction])
    row('P7 achievable Y within 24 updates',y.max(2))
    row('P7 Y R',yr)
    row('P7 O',pick(y,o))
    row('P7 one delay earlier, Y difference',yr-pick(y,np.maximum(r-1,0)))
    row('P7 one delay later, Y difference',yr-pick(y,np.minimum(r+1,24)))
    truth=x[:,:,:,0]
    risk=pr['risk']
    print('Candidate waits A64 ranking rivals, Brier, best chosen Y')
    for j,name in enumerate(['full','no moment','unscaled','coast','sign A','noMC','noMA','Cpos','mCneg','A after kick']):
        fore=risk[:,:,j]
        q=(truth-fore[:,None])**2
        print(name,round(q.mean(),5),round(pick(y,fore.argmax(1)).mean(),5))
        if j in (1,3,7,8):
            row('P7 '+name+' Brier−full A64',q-(truth-risk[:,None,:,0])**2)
            row('R Y minus best forecast '+name+' wait',yr-pick(y,fore.argmax(1)))
    for target,label in [(truth,'A64'),(y,'Y')]:
        risk_simple=np.array([target[late==j].mean((0,1)) for j in (0,1)])
        base=risk_simple[late.astype(int)][:,None,:]
        row('P7 '+label+' sign-clock Brier−field A64',
            (target-base)**2-(target-risk[:,None,:,0])**2)
    print('Informed controls get actual future states. Uninterrupted 64 through each clock.')
    d=info[:,None,None,3]
    frontier=z['threshold']
    for j in (0,1,3,4):
        forecast=(d>np.maximum(frontier[...,4],frontier[...,j]))
        print('informed',j,'hit',round((truth==forecast).mean(),6))
    print('C sign, mC sign hit',(truth==(z['c']>0)).mean(),(truth==(z['mc']<0)).mean())


if __name__=='__main__':
    action=sys.argv[1]
    if action=='report':
        report(ROOT)
    else:
        n=int(sys.argv[2])
        dest=WORK if '--pilot' in sys.argv else ROOT
        save(dest/(action+'.npz'),generate(action,n,dest))
