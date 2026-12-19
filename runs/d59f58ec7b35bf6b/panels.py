"""Behavior on unseen sign cubes and interventions at the input to the final ReLU."""
import sys
import time

import numpy as np

from acquire import task
from cube import CACHE, PREF, SIGNS, TAIL, Y, prefix, unpack
from engine import coords, expand, with_channel
from geometry import paired
from summary import RAW, diff, report, table


def ratios(seed, n):
    rng = np.random.default_rng(seed)
    q = np.sort(abs(rng.standard_normal((n,4))),axis=1)
    q = q[:,:3]/q[:,3:]
    noise = rng.uniform(.95,1.05,(n,4))*[5,6,8,9]
    j = noise[:,:3]/noise[:,3:]
    r = np.vstack([q,j,q])
    l,v,h = r.T
    swapped = np.arange(3*n)>=2*n
    a,b = np.where(swapped,1,v),np.where(swapped,v,1)
    tail = np.stack([-h,-l,l,h],1)
    donor = l+(h-l)*rng.random(3*n)
    return np.column_stack([a,b]),tail, np.column_stack([np.where(swapped,1,donor),np.where(swapped,donor,1)])


def canonical(w):
    a,r,o=unpack(w)
    _,k,q=prefix(w)
    scale=np.sqrt(a*a+(k*k+q*q).mean(1))
    assert np.all(scale>0)
    return a/scale, r*scale[:,None]/scale[:,:,None], (o-o.mean(1,keepdims=True))*scale[:,None]


def drive(a,r,pairs,second=None):
    h=np.maximum(a[:,None,None]*SIGNS[None,None,:,:1]*pairs[None,:,None,:1],0)
    k=np.maximum(a[:,None,None]*SIGNS[None,None,:,1:]*pairs[None,:,None,1:]+h@r.swapaxes(1,2)[:,None],0)
    return k@(r if second is None else second).swapaxes(1,2)[:,None]


def decide(a,o,q,tail):
    h=np.maximum(q[...,None,:]+a[:,None,None,None]*tail[None,:,None,:,None],0)
    z=h@o.swapaxes(1,2)[:,None,None]
    pred=z.argmax(-1)
    win=np.where((z==z.max(-1,keepdims=True)).sum(-1)==1,pred,-1)
    return pred,win


def label(lab,n):
    y=Y[{'P':0,'Q':1,'N':2}[lab]].reshape(4,4)
    switch=y[[0,2,1,3]]
    return np.concatenate([np.broadcast_to(y,(2*n,4,4)),np.broadcast_to(np.where(switch==0,1,switch),(n,4,4))])


def singular(m):
    u,d,v=np.linalg.svd(m)
    return u[:,:,:1]*d[:,None,:1]@v[:,:1]


def outcomes(w,lab,panel,full=False):
    pairs,tail,donor=panel
    n=len(tail)//3
    y=label(lab,n)
    a,r,o=canonical(w)
    q=drive(a,r,pairs)
    pred,win=decide(a,o,q,tail)
    ok=win==y
    res={}
    for name,sl in [('global',slice(0,n)),('jitter',slice(n,2*n)),('swap',slice(2*n,None))]:
        res[name+'Acc']=ok[:,sl].mean((1,2,3))
        res[name+'S']=ok[:,sl].all((2,3)).mean(1)
    res['ties']=(win[:,:n]==-1).mean((1,2,3))
    if not full:
        return res
    pairs,tail,donor=pairs[:n],tail[:n],donor[:n]
    pred,win,q,y,ok=pred[:,:n],win[:,:n],q[:,:n],y[:n],ok[:,:n]
    anchor=drive(a,r,np.array([[6/9,1.]]))[:,0]
    _,_,v=np.linalg.svd(anchor)
    u=v[:,None,None,0,:]
    u=u*np.where((anchor.mean(1)[:,None,None]*u).sum(-1,keepdims=True)<0,-1,1)
    sham=v[:,None,None,1,:]
    project=lambda x: (x*u).sum(-1,keepdims=True)
    centroids=(anchor+anchor[:,::-1])*.5
    other=drive(a,r,donor)
    swapped=other[:,:,[2,3,0,1]]
    alt,signed=decide(a,o,swapped,tail)
    # Physical transplant keeps the donor first sign flipped and second sign untouched.
    changed=alt!=pred
    mean=lambda z:z.mean((1,2,3))
    res.update(donorChange=mean(changed),sameChange=mean(decide(a,o,other[:,:,::-1],tail)[0]!=pred),
               donorAcc=mean(signed==y[:,[2,3,0,1]]),nativeError=mean(~ok))
    amount=project(swapped-q)
    rankq=drive(a,singular(r),pairs)
    for name,x in [('rank',rankq),('one',project(q)*u),('size',np.linalg.norm(q,axis=-1,keepdims=True)*u),
                   ('means',np.broadcast_to(centroids[:,None],q.shape))]:
        pr,ws=decide(a,o,x,tail)
        res[name+'Match']=mean(pr==pred)
        res[name+'Errors']=mean((pr==pred)&~ok)
        res[name+'S']=(ws==y).all((2,3)).mean(1)
    for name,x in [('scalar',q+amount*u),('orth',q+amount*sham),('orthNeg',q-amount*sham)]:
        pr,_=decide(a,o,x,tail)
        res[name+'Agree']=mean(pr==alt)
        res[name+'Change']=mean(pr!=pred)
        res[name+'Hit']=mean((pr==alt)&changed)
    res['partnerHit']=mean(((2-pred)==alt)&changed)
    return res


def phase(w,w2,panel):
    pairs,tail,_=panel
    a,r,o=unpack(w)
    alt=unpack(w2)[1]
    z,wins=decide(a,o,drive(a,r,pairs),tail)
    y=label('P',len(tail)//3)
    early,_=decide(a,o,drive(a,alt,pairs,r),tail)
    late,_=decide(a,o,drive(a,r,pairs,alt),tail)
    # Ties use the declared first-index rule in both the forecast and the direct model.
    pred1=z[:,:,[2,3,0,1]]
    pred2=decide(a,o[:,::-1],drive(a,r,pairs),-tail)[0]
    res={}
    mean=lambda x:x.mean((1,2,3))
    for key,actual,pred in [('early',early,pred1),('late',late,pred2)]:
        res[key+'Match']=mean(actual==pred)
        res[key+'Changed']=mean(actual!=z)
        res[key+'Hits']=mean((actual!=z)&(actual==pred))
        res[key+'Null']=mean(actual==(2-z if key=='early' else z))
        res[key+'Errors']=mean((wins!=y)&(actual==pred))
    res['error']=mean(wins!=y)
    return res


def grouped(fn,w,panels,w2=None,chunk=8):
    result=[]
    for i in range(0,len(w),chunk):
        args=[m[i:i+chunk] for m in ([w] if w2 is None else [w,w2])]
        rows=[fn(*args,p) for p in panels]
        result.append({k:np.mean([r[k] for r in rows],axis=0) for k in rows[0]})
    return {k:np.concatenate([r[k] for r in result]) for k in result[0]}


def safe(a,b):
    return a/b if b else float('nan')


def panel_report(groups,nets,panels,limit):
    rows={}
    for k,lab in groups.items():
        w=nets[k][:limit]
        r=grouped(lambda x,p:outcomes(x,lab,p,True),w,panels)
        for name in ('scalar','orth','orthNeg'):
            den=(r['donorChange']+r[name+'Change']).mean()
            r[name+'F1']=np.full(len(w),safe(2*r[name+'Hit'].mean(),den))
        for name in ('rank','one','size','means'):
            r[name+'ErrRecall']=np.full(len(w),safe(r[name+'Errors'].mean(),r['nativeError'].mean()))
        r['partnerRecall']=np.full(len(w),safe(r['partnerHit'].mean(),r['donorChange'].mean()))
        rows[k]=r
        RAW[k+'globalS']=r['globalS']
        RAW[k+'jitterS']=r['jitterS']
    table('actual strict',rows,['globalAcc','globalS','jitterAcc','jitterS','swapAcc','swapS','ties'])
    table('alternative choice match',rows,[a+b for a in ('rank','one','size','means') for b in ('Match','ErrRecall','S')])
    table('physical donors vs replacing one component',rows,
          ['donorChange','sameChange','donorAcc','scalarAgree','scalarF1','orthAgree','orthF1',
           'orthNegF1','partnerRecall'])
    for k,r in rows.items():
        if k in ('pulse','fullP','channel','wrongChannel','normalP','normalN','fixedP','fixedN'):
            report('external-'+k,{m:r[m] for m in ['globalS','jitterS','scalarAgree','oneMatch','rankMatch']}|
                   {'scalar-over-sham':r['scalarAgree']-.5*(r['orthAgree']+r['orthNegAgree'])},seed=1997010)

def normal(root, key, age=16384):
    parts=[]
    for path in sorted(root.glob('normal[0-9]*.npz')):
        with np.load(path) as f:
            if key+str(age) in f:
                parts.append(f[key+str(age)])
    return np.concatenate(parts)


def groups(root,small):
    orig=np.load(root/'fixed.npz')
    ordinary=np.load(root/'full.npz')
    factor=np.load(root/'rank.npz')
    scalar=np.load(root/'scalar.npz')
    seeds=np.arange(1998000,1998016) if small else np.arange(1988200,1989224)
    shift=paired(seeds)[1]
    groups={}
    nets={}
    def add(k,w,lab='P'):
        groups[k]=lab
        nets[k]=w
    for label in 'PQN':
        add('fixed'+label,orig[label+'8192'],label)
        add('normal'+label,normal(root,label),label)
        add('full'+label,ordinary[label+'8192'],label)
    for label in 'PN':
        add('factor'+label,expand(factor[label+'rank']),label)
    for key in ('paired','pulse','reverse'):
        add(key,expand(coords(scalar[key+'8192'], shift)))
    channel=np.load(root/'channel.npz')
    _,_,_,_,d=task(seeds if small else np.arange(1989300,1990324))
    for label,k in [('channel','p'),('wrongChannel','m'),('maxGradient','g'),('cheap','k')]:
        add(label,with_channel(channel[2*k+'_8192'],d[k]))
    add('noisyP',ordinary['P0.125'])
    add('noisyQ',ordinary['Q0.125'],'Q')
    return groups,nets


def test(root,small):
    count=16 if small else 128
    panels=[ratios(s,count) for s in (1994000,1994001)]
    cls,nets=groups(root,small)
    panel_report(cls,nets,panels,16 if small else 64)
    for head in ('full','noisy','fixed','normal'):
        w,w2=nets[head+'P'],nets[head+'Q']
        n=16 if small else (128 if head=="full" else 64)
        rows=grouped(phase,w[:n],panels,w2[:n])
        print(head,'conditional error replay',*[rows[k+'Errors'].mean()/rows['error'].mean() for k in ['early','late']])
        report('phase-'+head,{k:v for k,v in rows.items() if 'Errors' not in k},seed=1997012)
    np.savez_compressed(root/'external.npz',**RAW)


if __name__=='__main__':
    start=time.process_time()
    test(CACHE/sys.argv[1],sys.argv[1]=='pilot')
    print('CPU external',time.process_time()-start)
