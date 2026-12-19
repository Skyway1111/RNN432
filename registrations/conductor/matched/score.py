"""Accuracy and sender rankings at paired doses."""
from study import *
from paired_ci import Votes
NAMES=['raw5','matched1','matched5']
U,V=np.triu_indices(15,1)
def load(smoke=False):
    if smoke:
        w=models()
        def one(i):
            y=match(w[i],i)
            return dict(**y,**predict(y['w']),obs=raw(y['w'],i,32768))
        data=[one(i) for i in [0,2,6,13]]
    else:
        assert lock()==(DATA/'lock').read_text()
        assert all((DATA/f't{i}.npz').exists() for i in KEYS)
        data=[dict(**np.load(DATA/f'p{i}.npz'),**np.load(DATA/f't{i}.npz')) for i in KEYS]
    return {k:np.stack([d[k] for d in data]) for k in data[0]}
def ties(a,b):return .5+.5*np.sign(a-b)
def concord(a,b):
    return .5+.5*np.sign((a[...,U]-a[...,V])*(b[...,U]-b[...,V]))
def grouping(a):
    return a[:,1:].reshape(len(a),3,15,2,*a.shape[2:])
def score(s,count=COUNT,b=20000):
    n=len(s['w'])
    ci=Votes(n,3420003,b)
    ch=s['charge']
    print('starts',n,'positive detector',s['valid'].sum(),'inactive senders',(~s['active']).sum(),'failed',s['fail'].sum(),'cost min/mean/max',ch.min((0,1)),ch.mean((0,1)),ch.max((0,1)))
    assert (ch<=CAP).all()
    v=s['obs'].sum(1)/count
    p,g,l,F=v.transpose(2,0,1)
    D=l-g
    Q=g+l
    np.testing.assert_allclose(p[:,0:1]-p,D,atol=1.e-14)
    assert np.all(Q<=F)
    q=grouping(Q);d=grouping(D);flip=grouping(F)
    sigma=(q-d*d)*(count/(count-1))
    pred=grouping(s['pred'][:,0:1]-s['pred'])
    cost=grouping(ch)//2880
    cost0=ch[:,0:1,None,None]//2880
    p1=grouping(p)[...,None];p0=p[:,0:1,None,None,None]
    joint=sigma[...,None]
    v1=p1*(1-p1)*count/(count-1)
    v0=p0*(1-p0)*count/(count-1)
    spent=v1/cost+v0/cost0-(v1+v0-joint)/np.maximum(cost,cost0)
    ref=grouping(s['obs'].transpose(0,2,1,3))*(2/count)
    md=ref[...,2]-ref[...,1]
    mq=ref[...,2]+ref[...,1]
    np.testing.assert_allclose(md.mean(-1),d)
    print('base',p[:,0].mean())
    print('focal vs weak',[(key,round(x[:,0].mean(),6),round(x[:,8:].mean(),6)) for key,x in zip(TAGS,s['f'].transpose(1,0,2))])
    cq=q.mean(-1)
    ratio=[]
    for j,name in enumerate(NAMES):
        y=cq[:,j]
        w=y[:,8:]
        t=y[:,0]
        ci.mean(name+' Q focal',t)
        ci.mean(name+' Q weak',w)
        ratio.append(ci.ratio(name+' Q ratio',t,w,1.30 if j==0 else .65,None if j==0 else 1.30))
        ci.ratio(name+' Q vs all',t,y[:,1:])
        ci.mean(name+' P beats weak',ties(t[:,None],w))
        ci.mean(name+' focal rank',1+ties(y[:,1:],t[:,None]).sum(1))
        sign=np.sign(s['coeff'])
        same=sign[:,8:]==sign[:,:1]
        if same.sum()>0:ci.show(name+' Q same sign',ci.pool((same*t[:,None]).mean(1))/ci.pool((same*w).mean(1)))
        print('same sign weak',same.sum(),'of',same.size)
        for kind,a in [('Q',q),('D',d),('winner',flip)]:
            x=a[:,j]
            print(name,kind,'focal+,−   weak+,−  other+,−',x[:,0].mean(0),x[:,8:].mean((0,1)),x[:,1:].mean((0,1)))
        cc=concord(y[:,None],s['f']).mean(-1)
        print('concordance '+name,dict(zip(TAGS,cc.mean(0).round(5).tolist())))
        ci.mean(name+' split Q',concord(*np.moveaxis(mq[:,j].mean(2),-1,0)))
        if j==0:
            ci.mean('raw act',cc[:,2],lo=.78)
            ci.mean('raw act-pulse',cc[:,2]-cc[:,3],lo=.09)
        else:
            ci.mean(name+' direct',cc[:,6],lo=.62)
            for h in [2,3,5]:ci.mean(name+' direct vs '+TAGS[h],cc[:,6]-cc[:,h],lo=.10)
    ci.show('raw−matched5 Q advantage',ratio[0]-ratio[2],lo=.30)
    for j,name in enumerate(NAMES):
        print('effect forecast',name)
        err=pred[:,j]-d[:,j,:,:,None]
        mse=err**2-joint[:,j]/count
        mse0=d[:,j]**2-sigma[:,j]/count
        var=joint[:,j]/(CAP//2880)
        held=md[:,j]
        cross=np.prod(pred[:,j,:,:,:,None]-held[:,:,:,None,:],axis=-1)
        pts=[]
        for h,cap in enumerate(CAP):
            a=mse[...,h]; tag=name+' '+str(cap)
            m=ci.ratio(tag+' iid',a,var[...,h]);pts.append(m)
            ci.ratio(tag+' actual',a,spent[:,j,:,:,h])
            ci.ratio(tag+' iid focal',a[:,0],var[:,0,:,h])
            ci.ratio(tag+' zero',a,mse0,hi=1 if j and h==3 else None)
            print('bias, MAE, mse, ref check, iid, zero',err[...,h].mean(),abs(err[...,h]).mean(),a.mean(),cross[...,h].mean(),var[...,h].mean(),mse0.mean())
        print(name,'pointwise upper <1',sum(np.quantile(m[1:],.975)<1 for m in pts))
        if j:ci.tests[name+' >=3 individual']=sum(np.quantile(m[1:],.975)<1 for m in pts)>=3
        last=pred[:,j,:,:,-1].mean(-1)
        target=d[:,j].mean(-1)
        acc=concord(target,last)
        ci.mean(name+' D ranking',acc,lo=.78 if j==2 else None)
        ci.mean(name+' split D',concord(*np.moveaxis(held.mean(2),-1,0)))
        for h in [3,6,8,12]:
            r=concord(target,s['f'][:,h])
            ci.mean(name+' D vs '+TAGS[h],acc-r,lo=.11 if j==2 and h in [3,6] else None)
    ci.tally()
if __name__=='__main__':
    if 'pilot' in sys.argv:score(load(True),32768,499)
    else:score(load())
