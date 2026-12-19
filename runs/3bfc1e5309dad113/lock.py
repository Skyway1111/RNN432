"""Post-primary intervention. Hold subsets on a fresh paired N trajectory at every update."""
import sys
from time import process_time

import numpy as np
import torch as th
from archive import SEEDS,gather,validate
from az.field import unpack
from az.zoo import flat
from experiments.reversal import cases
from force import geometry
from measure import one
from predict import draws,Response
from spec import BATCH,FIRST,R,STEPS,load,save
from train import grads,resume,sample

ARMS=('free','lock','Rfree','outer')
J=np.searchsorted(STEPS,32)


def unlocked(in_set):
    rn=np.zeros(432,bool)
    rn[R]=True
    alone=np.zeros(432,bool)
    alone[R]=in_set
    return [np.ones(432,bool),alone,rn,alone|~rn]


def forecast(seed,check):
    p=load('pred',seed)
    w=unpack(load('fork',seed)['row'][0].astype(float),16,10)
    g=geometry(w,draws(seed<FIRST)[2])
    f=p['parts'].sum(0)
    estimates=np.zeros((2,len(ARMS),432))
    for i,mask in enumerate(p['masks'][:2]):
        source=f*unlocked(mask)[1]
        for j,cols in enumerate(unlocked(mask)):
            h=Response(g[np.ix_(cols,cols)],p['pre'][cols])
            estimates[i,j,cols]=h(source[cols])[J]
    d=estimates@f
    np.testing.assert_allclose(d[:,0],p['pred'][:2,J],atol=2e-13)
    return save('estimate_lock',seed,check,pred=d,delta=estimates)


def intervene(seed,offset,arms):
    row=load('fork',seed)['row']
    p=load('pred',seed)
    masks=th.from_numpy(p['masks'].reshape(-1,16,16))
    pre=th.tensor(p['pre'][R].reshape(16,16),dtype=th.float32)
    rng=sample(seed,offset)
    x=[th.randn(BATCH,10,generator=rng) for _ in range(32)]
    ref=[]
    def run(arm,cols):
        net,opt,sch=resume(seed,row)
        params=list(net.parameters())
        free=[a.reshape(v.shape) for a,v in zip(th.from_numpy(cols).split([16,256,160]),params)]
        initial=None
        for i,batch in enumerate(x):
            grads(net,batch,arm,masks,pre)
            opt.step()
            sch.step()
            with th.no_grad():
                if arm==7:
                    ref.append([v.detach().clone() for v in params])
                else:
                    for v,z,m in zip(params,ref[i],free):
                        v.copy_(th.where(m,v,z))
            if i==0:
                initial=flat(net)
        return initial,flat(net)
    _,native=run(7,np.ones(432,bool))
    final=np.zeros(arms.shape)
    for i,group in enumerate(arms):
        for j,cols in enumerate(group):
            first,final[i,j]=run(8+i,cols)
            if j==0:
                start=first
            np.testing.assert_array_equal(start,first)
            np.testing.assert_array_equal(native[~cols],final[i,j,~cols])
    return dict(native=native.astype('f'),final=final.astype('f'),probe=x[-1][0].numpy())


def train(seed,check):
    arms=np.array([unlocked(mask) for mask in load('pred',seed)['masks'][:2]])
    return save('lock',seed,check,**intervene(seed,4,arms))


def evaluate(seed,check):
    p=load('pred',seed)
    z=load('lock',seed)
    scores=[]
    for k in range(2):
        q=cases(9,1,(972860 if seed<FIRST else 973160)+k,4096)
        def score(w):
            return np.array(one(w,(q,None,None,None,None,None),False)[:6])
        base=score(z['native'])
        edges=[]
        for mask,rows in zip(p['masks'],z['final']):
            use=unlocked(mask)[1]
            patches=[np.where(use,rows[0],z['native']),np.where(use,z['native'],rows[0])]
            edges.append([base-score(v) for v in [*rows,*patches]])
        scores.append(edges)
    return save('lockscore',seed,check,scores=np.asarray(scores))


def report(dev):
    import report as r
    def source(key):
        if dev:
            return {k:np.stack([v,v]) for k,v in load(key,972980).items()}
        return gather(key)
    e,z,s=map(source,('estimate_lock','lock','lockscore'))
    validate('estimate_lock',e)
    validate('lock',z)
    validate('lockscore',s)
    n=len(e['pred'])
    rng=np.random.default_rng(973162)
    r.DRAWS=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=20000)])/n
    shift=z['native'][:,None,None,:].astype(float)-z['final']
    signals=s['scores'].mean(1)
    print('\nPost-primary clamp. N−edited +32, same t0, new seed+4M inputs. Both original masks.')
    print('name, predicted D, actual D, R10,H,L,Pair,old2H')
    for i,name in enumerate(['bottom','top']):
        v=signals[:,i]
        for j,label in enumerate((*ARMS,'patchSelected','patchOther')):
            a=f"{e['pred'][:,i,j].mean():.6f}" if j<len(ARMS) else 'NA'
            print(name,label,a,r.matrix(v[:,j].mean(0)))
        for j,label in enumerate(ARMS):
            r.line(name+' D '+label,v[:,j,0],0 if j<2 else None,'<' if i==0 and j==0 else '>')
            r.line(name+' H '+label,v[:,j,2])
        r.line(name+' D(free)−D(lock)',v[:,1,0]-v[:,0,0],.005 if i==0 else None)
        r.line(name+' D(Rfree)−D(outer)',v[:,3,0]-v[:,2,0])
        r.line(name+' patchSelected D',v[:,4,0])
        r.line(name+' patchOther D',v[:,5,0])
        print(name,'free negatives, lock positives, both',
              (v[:,0,0]<0).sum(),(v[:,1,0]>0).sum(),((v[:,0,0]<0)&(v[:,1,0]>0)).sum())
    obs=signals[:,:,:4,0]
    r.gain('restricted +32 D vs zero',e['pred'].reshape(n,-1),0.,obs.reshape(n,-1))
    r.gain('restricted +32 D vs same free',e['pred'][:,:,1:].reshape(n,-1),
           np.repeat(e['pred'][:,:,:1],3,axis=2).reshape(n,-1),obs[:,:,1:].reshape(n,-1))
    immediate=source('pred')['immediate'][:,:2,J]
    r.gain('restricted +32 D vs uncoupled',e['pred'].reshape(n,-1),
           np.repeat(immediate[:,:,None],4,axis=2).reshape(n,-1),obs.reshape(n,-1))
    r.gain('restricted displacement vs zero',e['delta'].reshape(n,-1),0.,shift.reshape(n,-1))
    for k in range(2):
        print('panel',k,'bottom and top D by lock arm',r.matrix(s['scores'][:,k,:,:4,0].mean(0).ravel()))


if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='report':
        report('dev' in args)
    elif cmd=='freeze':
        from spec import CACHE
        assert not any((CACHE/f'lock{s}.npz').exists() for s in SEEDS)
        validate('estimate_lock',gather('estimate_lock'))
    else:
        first,count,*more=args
        for seed in range(int(first),int(first)+int(count)):
            start=process_time()
            chunks=[]
            if cmd in ('all','pilot','predict'):
                chunks.append(forecast(seed,'--check' in more))
            if cmd!='predict':
                chunks.extend([train(seed,'--check' in more),evaluate(seed,'--check' in more)])
            print(seed,*chunks,round(process_time()-start,4),flush=True)
