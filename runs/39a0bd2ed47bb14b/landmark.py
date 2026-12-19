"""Pre-release prognosis using independent panels and either archived or untouched inputs."""
import sys
from common import *
from features import path
from probe import analyse,make,probe
from pack import HERE,CACHE,TOTAL,load,write
from study import rho,auc,interval,describe,ratio

FORECAST = ['clock','A32','Q32','J32','pol','acc','gain','linear mix']
KEYS = ['Y','J','V','six']
P = make(1711014,2048,8192)
T = make(1711024,2048,8192)


def signal(w,early,p):
    j,I,A = select(w)
    J = [i for i in range(16) if i not in I][:3]
    v,_ = analyse(w,np.r_[j,I,0,J],p)
    x = p[1]
    u = (run(early,x)@unpack(early)[2].T).argmax(1)
    adj = np.clip(v['Jauto']/v['D'],-2.,2.) if abs(v['D'])>1.e-10 else 0.
    return [np.log1p(A),np.log1p(np.linalg.norm(path(w))),adj,polarity(w),v['acc'],
            v['acc']-(u==x.argsort(1)[:,-2]).mean(),v['Vauto'],v['six'],v['D'],v['Jauto']]


def regression(x,y,test):
    mu,s = x[:,:6].mean(0),x[:,:6].std(0).clip(min=1e-9)
    X,U = (x[:,:6]-mu)/s,(test[:,:6]-mu)/s
    cols = [[],*[[i] for i in range(6)],list(range(6))]
    out = []
    for c in cols:
        A = X[:,c]
        b = np.linalg.solve(A.T@A+16*np.eye(len(c)),A.T@(y-y.mean(0)))
        out.append(y.mean(0)+U[:,c]@b)
    return np.stack(out,1)


def dev():
    old = previous()
    x = np.array([signal(row[7],row[1],P) for row in old])
    y = np.array([signal(row[15],row[7],T) for row in old])[:,[0,2,6,7]]
    result = regression(x,y,x)
    assert np.isfinite(result).all()
    print('Development landmark',result.shape,digest(x,y,result))
    print('Development models, pair Y,J,V,six within sample')
    print(*FORECAST)
    print(((result-y[:,None])**2).mean(0))
    return x,y


def basis(w,x):
    a,r,o = unpack(w)
    s = np.sqrt((run(w,x,True)**2).mean((0,1))).clip(min=1e-20)
    return a/s,r*s/s[:,None],o[:8].std(0)*s


def mixes(w,z,x):
    # Average the two orders of updating the selected receivers and everything else.
    src = [basis(net,x) for net in (w,z)]
    I = [select(net).i for net in (w,z)]
    values = np.empty((2,2,2))
    for i,ids in enumerate(I):
        for j,(a,_,sd) in enumerate(src):
            for k,(_,r,_) in enumerate(src):
                q = np.maximum(-r[ids],0)*np.maximum(a,0)*sd[ids,None]
                g = np.linalg.norm(q,axis=0).max()/np.linalg.norm(sd[ids]*a[ids])
                values[i,j,k] = np.log1p(g)
    site = .5*((values[1,0,0]-values[0,0,0])+(values[1,1,1]-values[0,1,1]))
    recurrence = (values[:,:,1]-values[:,:,0]).mean()
    rest = (values[:,1,:]-values[:,0,:]).mean()
    delta = values[1,1,1]-values[0,0,0]
    assert abs(delta-site-recurrence-rest)<1e-10
    assert abs(values[0,0,0]-np.log1p(select(w).gain))<1e-10
    assert abs(values[1,1,1]-np.log1p(select(z).gain))<1e-10
    return [delta,site,recurrence,rest,np.expm1(values[1,0,0]),np.expm1(values[0,1,1]),
            np.linalg.norm(path(w)),np.linalg.norm(path(z))]


def produce():
    x,y = dev()
    early = load(HERE/'prefix.npz',['w'])['w'][:,0]
    middle = np.concatenate([load(CACHE/f'active_{first}.npz',['w'])['w'][:,0,-1] for first in range(F,F+TOTAL,64)])
    obs = np.array([signal(w,e,P) for w,e in zip(middle,early)])
    pred = regression(x,y,obs)
    assert np.isfinite(obs).all() and np.isfinite(pred).all()
    print('Before release. Natural W, forecasts',digest(middle),digest(obs,pred))
    write('landmark',dict(obs=obs,pred=pred,devx=x,devy=y),True)


def analysis():
    d = load(HERE/'landmark.npz')
    early = load(HERE/'prefix.npz',['w'])['w'][:,0]
    cur = load(HERE/'active.npz',['w'])['w']
    end = load(HERE/'release.npz',['w','repeat32'])
    late = end['w']
    w = cur[:,0]
    y = np.array([signal(z,e,T) for z,e in zip(late[:,0],w)])
    out = y[:,[0,2,6,7]]
    alg = d['pred']
    obs = d['obs']
    from study import Draw
    from score import ARMS,AFTER
    boot = Draw(len(y))
    print('Independent 32768→65536 controls from landmark. Clipped J ratios at ±2 only for regression.')
    for i,k in enumerate(KEYS):
        mse = (alg[:,:,i]-out[:,i:i+1])**2
        print(k,'Y J V six correlations and model MSE',*FORECAST)
        print('MSE',*(mse.mean(0).round(7)))
        print('rho',*[round(float(rho(obs[:,j],out[:,i])),6) for j in range(8)])
        for col in (1,2,3):
            boot.mean(k+' MSE '+FORECAST[col]+' minus mix',mse[:,col]-mse[:,-1])
    strong = out[:,0]>np.log(11)
    for j in (0,1):
        flag = obs[:,j]>np.log(4)
        print(['A32','Q32'][j],'>3 predicts A64>10 TP FP FN TN AUC',
              *(((flag==a)&(strong==b)).sum() for a,b in [(1,1),(1,0),(0,1),(0,0)]),
              auc(obs[:,j],strong))
    x = np.random.default_rng(1711015).normal(size=(256,10))
    print('Change in log(1+A), receiver selection, standardized recurrence, remaining input/output. Last two are coordinate-dependent on RMS basis.')
    print('Subgroup count, mean delta, select, R, IO, mean early A on later sites, mean late A on early sites, Q0,Q1 and mean pointwise selection ratio and Q0/Q1.')
    scenarios = [('N8-32',early,w)]+[(a+'32-64',cur[:,ARMS.index(a)],late[:,i]) for i,a in enumerate(AFTER)]
    scenarios.append(('X32-64',end['repeat32'],late[:,-1]))
    for tag,src,dst in scenarios:
        lo,hi = old(src),old(dst)
        allq = np.array([np.linalg.norm(path(t)) for t in src])
        endq = np.array([np.linalg.norm(path(t)) for t in dst])
        new = (lo<3)&(hi>10)
        for name,ids in [('strong',(lo<=10)&(hi>10)),('new',new),('reverse',(lo>10)&(hi<3))]:
            if not ids.any():
                print(tag,name,0)
                continue
            rows = np.array([mixes(src[i],dst[i],x) for i in np.where(ids)[0]])
            f = rows[:,1]/rows[:,0]
            r = rows[:,6]/rows[:,7].clip(min=1e-20)
            print(tag,name,len(rows),*rows.mean(0).round(5),round(f.mean(),5),round(r.mean(),5),
                  'median',round(np.median(f),5),round(np.median(r),5),'Q0>3',int((rows[:,6]>3).sum()))
            if tag=='N32-64' and name=='new':
                print('selection >.5 and Q0/Q1 >.5 point',f.mean()>.5,r.mean()>.5)
                print('individual cases, change in J,V,six and Y components')
                for idx,row in zip(np.where(ids)[0],rows):
                    print(F+idx,*np.round([lo[idx],hi[idx],*(y[idx,[2,6,7]]-obs[idx,[2,6,7]]),*row],6))
                if len(rows)>1:
                    Draw(len(rows)).rows({'share sites':f,'share Q':r})
        print(tag,'n Q0>3 among A0<3',((lo<3)&(allq>3)).sum(),'Q0<3 and Q1>10',((allq<3)&(endq>10)).sum())


if __name__=='__main__':
    if sys.argv[1]=='check':
        from risk import change
        dev()
        with np.load(HERE/'calibration.npz') as z:
            w,v = z['legacy'][1,2:4,0]
        x = np.random.default_rng(1711015).normal(size=(256,10))
        print('962048 IE late transition',mixes(w,v,x))
        rng = np.random.default_rng(1711017)
        p = rng.permutation(16)
        c,d = [change(t,2.**rng.uniform(-5,5,16),p) for t in [w,v]]
        np.testing.assert_allclose(mixes(w,v,x),mixes(c,d,x),atol=1e-11)
    elif sys.argv[1]=='freeze':
        produce()
    else:
        analysis()
