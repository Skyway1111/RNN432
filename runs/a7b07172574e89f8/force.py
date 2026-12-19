"""Does the readout pressure equation identify the sign of the optimum at fixed geometry?"""
import sys
import numpy as np
from scipy.optimize import brentq

from base import *
from theory import R,Z,zero_pressure
from ring import steady

ARMS=('N','C−','C+','Kc−','Kc+','L−','L+','Kl−','Kl+')
MAIN=[1,2,5,6]
M=len(ARMS)
LAGS=(0,64,128,256,384)

def design():
    from forks import datasets
    s,z=datasets()
    i,j=np.where(z['land'][:,:,6]<=16384)
    ix=np.flatnonzero(s['take'])[i]
    lag=z['long'][i,j,2].astype(int)
    keys=np.column_stack([s['seed'][ix],j+10,s['t'][ix]+z['land'][i,j,6]+lag,s['p'][ix]])
    raw=z['window'][i,j,2,1]
    h=np.repeat(raw[:,None],M,axis=1)
    a,b,c,k,l,j,d,e=raw[:,0].T
    ratio=-a/b
    delta=j/ratio
    def offset(th):
        return np.sqrt(2)-1/np.hypot(1,th)+delta+np.hypot(1,delta)
    def rate(th):
        return R-th/np.hypot(1,th)
    theta=np.array([brentq(lambda q:rate(q)*v-offset(q)[n],0.,1.) for n,v in enumerate(l)])
    w=h[:,:,0]
    w[:,1:5,C]=(theta/ratio)[:,None]
    w[:,1:3,C]+=(.04/ratio)[:,None]*[-1,1]
    w[:,3:5,K]+=(.04/ratio)[:,None]*[-1,1]
    w[:,5:,C]=(.37/ratio)[:,None]
    w[:,5:,L]=(offset(.37)/rate(.37))[:,None]
    w[:,5:7,L]+=[-3,3]
    w[:,7:,K]+=[-3,3]
    angles=ratio[:,None]*w[:,:,C]
    assert np.all((angles>0)&(angles< -STAR)) and np.all(w[:,:,L]>1)
    assert np.all(w[:,:,K]+delta[:,None]<0)
    field=zero_pressure(w.reshape(-1,8)).reshape(-1,M)*(-a[:,None])/Z
    np.testing.assert_allclose(field[:,[3,4,7,8]],0,atol=1e-10)
    assert np.all(field[:,MAIN]*[1,-1,-1,1]>0)
    x=w.reshape(-1,8).copy()
    sol=steady(x).reshape(-1,M)
    x[:,D]=sol.ravel()
    assert abs(moments(x,True)[0][:,D]).max()<1e-6
    x[:,D]=0
    exact=moments(x,True)[0][:,D].reshape(-1,M)
    return dict(key=keys,state=h,analytic=field,theta=angles,opt=sol,polar=exact)

def train(s,t,xy):
    z=np.tile(s,(2,1,1))
    # First nine arms train D only. Last nine always train the whole model.
    hist=np.empty((len(xy)+1,len(z),3,8))
    hist[0]=z
    lr=eta(t+np.arange(len(xy)))
    for i,b in enumerate(lr):
        w,m,v=z.transpose(1,0,2)
        g=gradient(w,xy[i:i+1])[:,0,:8]
        m[:]=.9*m+.1*g
        v[:]=.999*v+.001*g*g
        y=b*m/(np.sqrt(v/(1-.999**(t+i+1)))+1e-8)
        y[:,D:]*=2
        w[:]=(1-.001*b)*w-y
        if i<256:
            z[:M,:,:D]=s[:,:,:D]
            z[:M,:,E]=s[:,:,E]
        hist[i+1]=z
    return hist

def run(job):
    key,s=job
    seed,stage,t,p=map(int,key)
    def inputs(stream,n):
        return np.random.default_rng([seed,stream,stage]).standard_normal((n,2,1024))
    x=s[:,0].copy()
    x[:,D]=0.
    g=gradient(x,inputs(72,256))[:,:,D]
    rows=[]
    for code in (70,71):
        path=train(s,t,inputs(code,384))
        d=path[129:257,:,0,D].reshape(128,2,M)
        w=path[list(LAGS),:,0].reshape(len(LAGS),2,M,8)
        rows.append(dict(mean=d.mean(0),occ=(d>0).mean(0),w=w))
    return dict(key=key,g=g.mean(1),se=g.std(1,ddof=1)/16,**stack(rows))

def verify(pred,obs):
    from audit import torch_grad,move
    exact(design(),pred)
    for i in [0,len(pred['key'])//2,-1]:
        exact(run((pred['key'][i],pred['state'][i])),{k:v[i] for k,v in obs.items()})
    seed,stage,t,p=map(int,pred['key'][0])
    s=pred['state'][0]
    xy=np.random.default_rng([seed,70,stage]).standard_normal((384,2,1024))
    a=train(s,t,xy)
    err=0.
    for h in (0,63,255,256,383):
        for k in range(2*M):
            z=a[h,k]
            q=move(z,torch_grad(z,xy[h]),t+h)
            if h<256 and k<M:
                q[:,:D]=s[k,:,:D]
                q[:,E]=s[k,:,E]
            err=max(err,np.max(abs(q-a[h+1,k])))
    assert err<1e-10
    print('P9 repeated predictions, sampled replays, autograd all arms across release, max error',err)

def report(x,y):
    from metrics import Panel,bound,decisions,compare,quantiles
    print('\nP9 supplemental pressure at fixed geometry. New draws after P4 unblinding.')
    np.testing.assert_array_equal(x['key'],y['key'])
    n=len(x['key'])
    p=Panel(x['key'][:,0])
    print('arms',ARMS,'landmarks',n,'distinct starts',p.n)
    for k in (1,2,5,6):
        print(ARMS[k],'min median max of θ, L, analytic gD(0), polar, MC, se, optimum')
        print(np.quantile(np.column_stack([x['theta'][:,k],x['state'][:,k,0,L],
              x['analytic'][:,k],x['polar'][:,k],y['g'][:,k],y['se'][:,k],x['opt'][:,k]]),[0,.5,1],0))
    g=y['g'][:,MAIN]
    ang=x['theta'][:,MAIN]
    test=g>0
    # At fixed θ=.37 use exactly the same real value in both L arms.
    ang[:,2:]=.37
    scores=[((ang<=q)==test).mean(1) for q in np.r_[-np.inf,np.unique(ang)]]
    fixed=max(scores,key=lambda a:a.mean())
    a=x['analytic'][:,MAIN]
    b=x['polar'][:,MAIN]
    hit=(g*a>0).mean(1)
    bound('P9 force sign',p.value('analytic force vs fresh batches',hit),'>',.95)
    p.value('best θ threshold on same test cases',fixed)
    bound('P9 force gain vs any θ cutoff',p.value('analytic minus best θ',hit-fixed),'>',.15)
    print('analytic / polar MAE vs sampled mean, min |z|',abs(g-a).mean(),abs(g-b).mean(),abs(g/y['se'][:,MAIN]).min())
    print('using fixed .45509, .50 gives sign accuracy',np.mean(test))
    print('mean gradient at D=0 over landmarks',y['g'].mean(0))
    table=Panel(np.repeat(x['key'][:,0],2))
    sign=np.sign(x['opt'][:,MAIN])
    print('finite vs limiting sign agreement',np.mean(sign*a<0))
    for f,name in enumerate(('freeze others through +256','always free')):
        d=y['mean'][:,:,f]
        occ=y['occ'][:,:,f]
        print(name,'mean D and occupancy over states 129:257 (129..256)',d.mean((0,1)),occ.mean((0,1)))
        acc=(d[:,:,MAIN]*sign[:,None]>0).mean(2)
        h=table.value(name+' mean D sign match vs D optimum',acc)
        if f==0:
            bound('P9 frozen mean sign',h,'>',.85)
            table.value('mean D MAE vs initial optimum',abs(d[:,:,MAIN]-x['opt'][:,None,MAIN]).mean(2))
        for site,j,k,limit in [('C',2,1,.18),('Kc',4,3,.01),('L',5,6,.15),('Kl',7,8,.01)]:
            val=table.value(ARMS[j]+' minus '+ARMS[k]+' D>0 occupancy',occ[:,:,j]-occ[:,:,k])
            if f==0:
                bound('P9 frozen '+site+' occupancy',abs(val) if site[0]=='K' else val,
                      '<' if site[0]=='K' else '>',limit)
            table.value('signed contrast in D',d[:,:,j]-d[:,:,k])
        poles=np.repeat(x['key'][:,3],2)
        for lag in (256,384):
            w=y['w'][:,:,LAGS.index(lag),f].reshape(2*n,M,8)
            prob=decisions(w,poles[:,None])[...,0]
            print('Y',lag,prob.mean(0))
            for j,k in ((2,1),(5,6)):
                m=compare(w[:,k],w[:,j],poles)
                print('lag',lag,ARMS[k],'to',ARMS[j],'mean transition',m.mean(0))
                table.value('difference in Y',prob[:,j]-prob[:,k])
                table.value('strict reversal',m[:,0])

if __name__=='__main__':
    action=sys.argv[1]
    if action=='forecast':
        save(ROOT/'forcepred.npz',design())
    elif action=='run':
        x=load(ROOT/'forcepred.npz')
        save(ROOT/'force.npz',stack(parallel(run,zip(x['key'],x['state']))))
    elif action=='verify':
        verify(load(ROOT/'forcepred.npz'),load(ROOT/'force.npz'))
    elif action=='report':
        report(load(ROOT/'forcepred.npz'),load(ROOT/'force.npz'))
