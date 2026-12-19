"""Read sealed crossing forecasts and paired decisions. All intervals resample starts."""
import sys
from pathlib import Path
import numpy as np
from acquire import proposals,observe,key,ages,init,fname,seal,follow,targets,digest,aggregate
from functools import cache
from time import process_time
from scipy.stats import spearmanr
ind=np.arange(10)
wrong=(ind[:,None,None]!=ind)&(ind[None,:,None]!=ind)
left,right=np.triu_indices(10,1)
primary=np.array([0,1,12,6,7])

def grid(x,t):
    wrongs=x*wrong
    pairs=x.sum(-1)
    P=pairs[...,left,right]+pairs[...,right,left]
    flat=aggregate(x)
    np.testing.assert_allclose(P.sum(-1),flat[...,0],atol=1e-14)
    return np.concatenate([targets(x,t),targets(wrongs,t),flat[...,1:3],P],axis=-1)
def sample(i,j,test):
    if test:
        u=700+i*4+j
        f=proposals(i,j,True)
        p=observe(init(i,j,True),ages[j],u,f['mask'],n=3,dev=True,steps=64)
    else:
        u=key(i,j)
        f=dict(np.load(fname('pre',i,j)))
        p=dict(np.load(fname('post',i,j)))
        assert f['source']==digest(dict(state=init(i,j)))
    S,n,t=f['mask'],f['name'],int(f['offset'])
    assert t==u%10 and (abs(S)==1).all() and (S[0]==1).all()
    for a,b in ((6,10),(7,11)):
        for l,r in ((0,16),(16,272),(272,432)):assert S[a,l:r].sum()==S[b,l:r].sum()
    assert S[1].sum()==S[2].sum()
    assert (np.diagonal(p['grid'],axis1=-3,axis2=-2)==0).all()
    truth=p['grid'].mean(0)/8192
    obs=grid(truth,t)
    acc=p['acc'].mean(0)/8192
    np.testing.assert_allclose(obs[:,6]-obs[:,7],acc[1]-acc[0],atol=1e-14)
    a=grid(f['exact'],t)
    b=grid(f['strip'],t)
    pair=grid(p['grid'][:2].mean(0)[follow]/8192,t)
    step=grid(p['future'].mean(0)/8192,t)
    metric=f['metric']
    norm=metric/metric[:,0,None]
    pieces=[(S[:,l:r]<0).sum(-1) for l,r in ((0,16),(16,272),(272,432))]
    return dict(exact=a,strip=b,truth=obs,acc=acc.T,future=np.concatenate([pair[None],step]),ratio=norm,
                cnt=[f['dead'],f['n'],f['target_n'],f['target_s']],picks=f['picked'],t=t,flip=np.stack(pieces,-1)),n
def pack(length,test):
    rows=[]
    names=None
    for i in range(length):
        for j in range(3):
            data,n=sample(i,j,test)
            if names is not None:np.testing.assert_equal(n,names)
            names=np.asarray(n)
            rows.append(data)
    return {k:np.stack([r[k] for r in rows]).reshape(length,3,*np.shape(rows[0][k])) for k in rows[0]},names
def weights(n):
    idx=np.random.default_rng(883652).integers(n,size=(20000,n))
    return np.concatenate([np.ones((1,n)),np.apply_along_axis(np.bincount,1,idx,minlength=n)])/n
def fmt(v):
    return '%.5f [%.5f,%.5f]'%(v[0],*np.quantile(v[1:],[.025,.975]))
def score(d,names):
    y,a,b=[d[k] for k in ('truth','exact','strip')]
    n=len(y)
    w=weights(n)
    def rep(t):
        return (w@t.reshape(n,-1)).reshape(len(w),*t.shape[1:])
    def pool(t):return rep(t.mean(1))
    def pick(x):return x[:,:,primary]
    def scalar(x):return pool(x).mean(1)
    ok=[]
    def test(title,v,low=-np.inf,high=np.inf):
        lo,hi=np.quantile(v[1:],[.025,.975])
        passed=np.isfinite(v).all() and lo>low and hi<high
        ok.append(passed)
        print('PASS' if passed else 'MISS',title,fmt(v))
    print('starts',len(y),'cuts',len(y)*3,'ages',ages,'offset counts',np.bincount(d['t'].ravel()))
    print('dead | lines | target | stripTarget min mean max',np.stack([fn(d['cnt'],axis=(0,1)) for fn in (np.min,np.mean,np.max)]))
    u,v=pool(y[...,:8]),pool(a[...,:8])
    print('Methods. observed total, target, others, neither correct, neither target/rest, gain, harm, forecasts total/target/others, strip total, correct1,correct2')
    for k,name in enumerate(names):
        print(name,np.r_[u[0,k],v[0,k,:3],b[:,:,k,0].mean(),d['acc'][:,:,k].mean((0,1))].round(6))
    print('P1. Absolute error in disagreements per start and age. Primary N,L,R,A,B.')
    for ix in primary:test('forecast/observed '+names[ix],v[:,ix,0]/u[:,ix,0],.80,1.30)
    e,base=pick(a),pick(y)
    target=base[...,0]
    err=scalar(abs(e[...,0]-target))
    baseline=scalar(abs(y[:,:,[0],0]-target))
    total=scalar(target)
    test('MAE/observed',err/total,high=.2)
    test('different incorrect',scalar(e[...,3])/scalar(base[...,3]),.65,1.50)
    test('MAE/assign N',err/baseline,high=.40)
    print('Pairwise L1 and total L1 divided by total disagreement. Entries from all 45 unordered pairs.')
    for label,x in [('exact',a),('strip',b),('N assigned',np.broadcast_to(y[:,:,[0]],y.shape))]:
        delta=np.abs(pick(x)-base)
        print(label,'45',fmt(scalar(delta[...,8:].sum(-1))/total),'all',fmt(scalar(delta[...,0])/total),
               'target',fmt(scalar(delta[...,1])/scalar(base[...,1])),'wrong',fmt(scalar(delta[...,3])/scalar(base[...,3])))
    for scale,ref in [('forecast',a[:,:,[0],0]),('measured',y[:,:,[0],0])]:
        for r,kind in enumerate(('train','CE','output','boundary')):
            pred=d['ratio'][:,:,r]*ref
            print('RMS',scale,kind,fmt(scalar(np.abs(pick(pred)-target))/total))
    print('P2. Deliberate suppression and alternatives')
    main=u[:,:,0]
    for g,h,r in [(1,0,.17),(1,2,.73),(12,0,.85)]:
        test(names[g]+'/'+names[h],main[:,g]/main[:,h],high=r)
    for j,age in enumerate(ages):
        test('L/N '+str(age),rep(y[:,j,1,0])/rep(y[:,j,0,0]),high=.2)
    test('(heavy-row)/N',(main[:,16]-main[:,13])/main[:,0],low=.015)
    for k,cut in [(3,.98),(4,.98),(5,.995)]:test('L/'+names[k],main[:,1]/main[:,k],high=cut)
    print('P3. Selectivity between target and other answers.')
    def compare(q,g=6,h=7,p=1):
        first=q[:,g,p]/q[:,h,p];second=q[:,g,p+1]/q[:,h,p+1]
        return first,second,first/second
    t,r,z=compare(u)
    test('A/B target',t,high=.60);test('A/B rest',r,low=1.30)
    test('select',z,high=.35)
    test('select/permuted',z/compare(u,10,11)[2],high=.45)
    t0,r0,_=compare(u,p=4)
    test('A/B wrong target',t0,high=.70);test('A/B wrong rest',r0,low=1.15)
    test('select/strip',z/compare(u,8,9)[2],high=.95)
    print('A/B total',fmt(main[:,6]/main[:,7]))
    for g,h in [(6,7),(8,9),(10,11),(17,0),(14,16)]:
        for title,q in [('actual',u),('boundary',v),('strip',pool(b[...,:8]))]:
            print(names[g],names[h],title,*(fmt(c) for c in compare(q,g,h)))
    print('Arms, swaps per layer (a,R,O), normalized RMS training, CE, output, interface')
    for name,fl,mt in zip(names,d['flip'].mean((0,1)),d['ratio'].mean((0,1)).T):
        print(name,fl.round(2),mt.round(4))
    print('mean absolute A−B difference over common units',np.mean(np.abs(d['ratio'][...,6]-d['ratio'][...,7]),(0,1)))
    print('P4. First two of 24 pairs, shared evaluation panel.')
    path=pool(d['future'][...,:8])
    assert list(names[follow])==['N','L','random','A','B','R']
    for j,step in enumerate((1,4,16,64)):
        x=path[:,j]
        eff=x[:,1,0]/x[:,0,0];ran=x[:,1,0]/x[:,2,0]
        focus,others,sel=compare(x,3,4)
        print('step',step,'L/N',fmt(eff),'L/random',fmt(ran),'target',fmt(focus),'other',fmt(others),'select',fmt(sel))
        print('observed total, target, neither, gain and harm N,L,random,A,B,R',x[0][:,[0,1,3,6,7]].round(6))
        if j==0: origin=sel
        if j==1:
            test('L/N step 4',eff,high=.55);test('L/random step 4',ran,high=.85);test('select step 4',sel,high=.75)
        if j==3:
            test('L/N step 64',eff,low=.25)
            test('select closer to one, log abs difference',abs(np.log(sel))-abs(np.log(origin)),high=0.)
            print('signed step64 - matched step1',fmt(sel-origin),'vs all step1',fmt(sel-z))
    print('result',sum(ok),'of',len(ok),'pointwise conditions')
    for j,age in enumerate(ages):
        print('age',age,'actual/predicted/strip by arm, row agreement with total row',np.mean(d['picks'][:,j]==d['picks'][:,j,:1],0))
        for k,name in enumerate(names):
            print(name,np.stack([q[:,j,k,:4].mean(0) for q in (y,a,b)]).round(6).ravel())
    print('45 answer pairs. Pooled over starts, ages, primary arms. i j actual, exact, strip.')
    for l,h,vals in zip(left,right,np.array([pick(x)[...,8:].mean((0,1,2)) for x in (y,a,b)]).T):
        print(l,h,*vals.round(7))
if __name__=='__main__':
    dev='dev' in sys.argv;tic=process_time()
    if not dev:print('seal',seal('pre'),seal('post'))
    d,names=pack(2 if dev else 128,dev)
    score(d,names)
    print('seconds',process_time()-tic)
