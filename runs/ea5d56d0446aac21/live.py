"""Actual CPU AdamW forks and disjoint-prefix scoring. No training data enter the forecasts."""
import sys,time
import torch
from az import zoo
from forecast import *
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
METHODS=('actual condL condCap condFrozen condTwo condOld condHalf '
         'L cap frozen two old half endpoint drift driftEnd plug single sibling siblingL').split()
CORE=['condL','condCap','L','drift']
HORIZONS=[1,4,16,64]

def train(g,i,stream=4,stops=(1,)):
    d,n=sz(g)
    array,seeds=raw(g)
    state=array[i]
    age=AGES[g]
    net,opt,schedule=zoo.training(zoo.initialize(int(seeds[i]),(d,n)))
    offset=0
    for p in net.parameters():
        w,m,v=[torch.from_numpy(z[offset:offset+p.numel()].copy()).reshape_as(p) for z in state]
        p.data.copy_(w)
        opt.state[p].update(step=torch.tensor(float(age)),exp_avg=m,exp_avg_sq=v)
        offset+=p.numel()
    assert offset==state.shape[1]
    schedule.last_epoch=age
    opt.param_groups[0]['lr']=schedule.base_lrs[0]*schedule.lr_lambdas[0](age)
    x=inputs(g,i,stream,stops[-1])
    trace=[]
    for t,b in enumerate(x,1):
        assert abs(opt.param_groups[0]['lr']-rate(d,age+t-1))<1.e-14
        batch=torch.from_numpy(b)
        zoo.update((net,opt,schedule),batch,batch.sort(dim=1,stable=True).indices[:,-2])
        if t==1:
            g0=torch.cat([p.grad.ravel() for p in net.parameters()]).numpy().astype(float)
            post=zoo.snapshot((net,opt,schedule))
            npgrad=grad(state[0],d,b)
            nppost=np.stack(adam(state,npgrad,d,age))
            same=np.stack(adam(state.astype(float),g0,d,age))
            diff=np.r_[abs(g0-npgrad).max(),abs(post-nppost).max(1),abs(post-same).max(1)]
        if t in stops: trace.append(zoo.flat(net))
    return np.stack(trace)-state[0],g0,diff

def compare(p,step,sib,priorsteps,soft=True):
    actual,mask=p.full(step)
    models=[p.base,actual]
    for dz in (step,priorsteps[0]):
        z=p.linear(dz)
        models.extend([z,variant(z,3),variant(z,2),variant(z,4),variant(z,5),p.secant(dz)])
    models.extend([p.full(priorsteps[0])[0],p.linear(priorsteps[2]),p.full(priorsteps[2])[0],
                   p.linear(priorsteps[1]),p.linear(priorsteps[3]),p.full(sib)[0],p.linear(sib)])
    assert len(models)==len(METHODS)+1
    what={s:models[j+1] for j,s in enumerate(METHODS)}
    meas,rawpart=p.sweep(models)
    avg=meas.mean(1)
    truth=meas[0]
    np.testing.assert_allclose(avg[:,2],avg[:,4]+avg[:,6]+avg[:,8],atol=1.e-12)
    np.testing.assert_allclose(avg[:,0],avg[:,18:21].sum(1),atol=1.e-12)
    np.testing.assert_allclose(avg[:,21],avg[:,22:25].sum(1),atol=1.e-12)
    np.testing.assert_allclose(avg[:,1],avg[:,6]-avg[:,8],atol=1.e-12)
    np.testing.assert_allclose(avg[0,2],avg[0,3],atol=1.e-12)
    assert np.max(avg[:,3]-np.minimum(avg[0,2],avg[:,2]))<1.e-12
    if soft:
        terms=[]
        for T in (1.,.25):
            base=p.soft(p.base,T=T)
            for m in ('L','condL'): terms.append(p.soft(what[m],T=T)-base)
        sm=np.stack(terms)
    else:
        sm=np.zeros((4,len(mask),2))
    part=rawpart[[METHODS.index(s) for s in ('condCap','cap')]]
    deriv=np.stack([part[:,:,0:4].sum(2),part[:,:,4:8].sum(2)],axis=2)
    estimates=np.concatenate([meas[:,:,:2],sm,deriv,np.zeros_like(deriv[:1])])
    # Conditional absolute error per prefix. Endpoints are scored before pooling by start.
    error=abs(estimates-truth[None,:,:2])
    pull=meas[:, :, 2]+truth[None,:,2]-2*meas[:,:,3]
    badspace=(truth[:,12]>0)|(truth[:,10]>0)
    candidates=np.stack([pull[METHODS.index(s)] for s in CORE]+[truth[:,12],truth[:,10],truth[:,32],
                     abs(deriv[0,:,0]-truth[:,0]),pull[2]*(~mask),pull[0]*(~mask),pull[0]*badspace])
    idx=candidates.argmax(axis=1)
    chosen=np.stack([idx,candidates.max(1)],axis=1)
    subset=np.stack([meas[:,mask].sum(1),meas[:,~mask].sum(1)])/len(mask)
    details=dict(metrics=avg,smooth=sm.mean(1),parts=part.mean(1),magnitude=abs(part).mean(1),
                 errors=error.mean(1),level=estimates.mean(1),churn=mask.mean(),subset=subset,
                 witness=chosen,bycase=np.array(digest(meas,part,sm)))
    return details,what,meas,part

def intervention(p,g,i,step,gradient):
    moves,resid=directions(g,i,step,gradient)
    models=[p.base,p.base,*[p.full(m)[0] for m in moves]]
    scores,_=p.sweep(models)
    return scores[1:].mean(1).reshape(8,2,-1),resid

def one(g,i,f,retest=False):
    state=raw(g)[0][i].astype(float)
    steps=f['steps'][i]
    w=state[0]; d,n=sz(g)
    train1,g0,diff=train(g,i,5 if retest else 4)
    train2,g1,diff2=train(g,i,4 if retest else 5)
    actual,sib=train1[0],train2[0]
    p=Prefix(w,draw(g,i,6 if retest else 3,f['config'][3]),d)
    out,what,meas,part=compare(p,actual,sib,steps)
    if not retest:
        idx=[METHODS.index(k) for k in ('L','endpoint','drift','single','plug')]
        for j in (0,1,2,4,6,8,10,14,16,18,19,20,21,22,23,24):
            np.testing.assert_allclose(out['metrics'][idx,j],f['summary'][i,:,j],atol=1.e-12,rtol=1.e-10)
        np.testing.assert_allclose(out['smooth'][[0,2]],f['softmean'][i],atol=1.e-13)
    arms,match=intervention(p,g,i,actual,g0)
    out.update(arms=arms,match=match,delta=actual,sib=sib,grad=g0,check=np.maximum(diff,diff2))
    return out

def acquire(g,count,retest=False,subset=False):
    folder=HOME if g<4 else TMP
    with np.load(folder/(f'seal{g}.npz' if g<4 else f'forecast{g}.npz')) as z: f={k:z[k] for k in z.files if k!='bank'}
    assert g==f['config'][0]
    assert count<=f['config'][1]
    np.testing.assert_array_equal(raw(g)[1][:count],f['ids'][:count])
    now=time.monotonic()
    records=[]
    for i in range(count):
        z=one(g,i,f,retest)
        records.append(z)
        if i==0 or (i+1)%16==0: print('scored',g,i+1,'retest',retest,'elapsed',round(time.monotonic()-now,3))
    name='repeat' if retest else 'live'
    if subset:
        with np.load(folder/f'{name}{g}.npz') as data:
            for k in z: np.testing.assert_array_equal(data[k][:count],np.stack([t[k] for t in records]))
        print('exact replay',name,g,count,'keys',list(z))
    else:
        save(folder/f'{name}{g}.npz',**{k:np.stack([t[k] for t in records]) for k in z},
             config=f['config'],ids=f['ids'][:count],keys=np.array(METHODS),measures=np.array(METRICS))

if __name__=='__main__':
    acquire(int(sys.argv[1]),int(sys.argv[2]),'repeat' in sys.argv,'subset' in sys.argv)
