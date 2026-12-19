"""Independent PyTorch optimizers, first-event and endpoint behavior. Single CPU compute thread."""
import sys
import time

import numpy as np
import torch as th

import acquire as ac
import engine as en
from check import ce, full, rank, reduced, symmetry
from cube import CACHE, H, L, PREF, X, Y, logits
from geometry import channel_logits, strict


def stepper(w):
    opt = th.optim.AdamW([w],lr=.02,weight_decay=.001,foreach=False)
    clock = th.optim.lr_scheduler.LambdaLR(opt,lambda t:min(1.,t/16384)*max(.01,.01**(2*t/2**20)))
    return opt,clock


def entrance(root,n):
    lock = np.load(root/'freeze.npz')
    actual = np.load(root/'steer.npz')
    blind = lock['init'][lock['B']][:n]
    n=len(blind)
    base = np.load(root/'fixed.npz')['Pev'][:n]
    refs=np.concatenate([base,actual['PF1ev'][:n],actual['PF-1ev'][:n]])
    w = th.tensor(np.tile(blind,(3,1)),requires_grad=True)
    opt,clock = stepper(w)
    vec=th.tensor(np.concatenate([lock['F'][:n]*s for s in (0,1,-1)]))
    x,y = th.tensor(X/9),th.tensor(Y[0])
    result = np.zeros_like(refs)
    result[:,0]=1025
    pending = th.ones(len(w),dtype=th.bool)
    p = th.tensor(PREF)
    for age in range(1025):
        opt.zero_grad()
        z,q=full(w,x)
        with th.no_grad():
            a=w[:,None,:4].abs()
            q=q[:,::4]
            band=(q.abs()>=L*a)&(q.abs()<=H*a)
            outside=(q.sign()*(q.abs()>H*a)*p[:,None]).sum(1)!=0
            first=pending & (band.any((1,2))|outside.any(1))
            if first.any():
                result[first,0]=age
                result[first,1]=(band[first].mT.flatten(1)*(1<<th.arange(16))).sum(1).numpy()
                result[first,2]=(outside[first]*(1<<th.arange(4))).sum(1).numpy()
                result[first,9:]=w[first].numpy()
                pending[first]=False
        if not pending.any() or age==1024:
            break
        ce(z,y).backward()
        before=w.detach().clone()
        opt.step()
        if 0<age<512:
            with th.no_grad():
                delta=w-before
                # Project on the orthogonal complement by a separate QR implementation.
                plane=th.linalg.qr(th.stack([delta,w.grad],2)).Q
                d=vec-(plane@(plane.mT@vec[:,:,None]))[:,:,0]
                w+=th.nn.functional.normalize(d,dim=1)*opt.param_groups[0]['lr']
        clock.step()
    for tag,sl in zip(('P','F+','F-'),np.split(np.arange(len(w)),3)):
        mismatch=np.any(result[sl,:3]!=refs[sl,:3],1)
        print('stock first exit',tag,n,'mismatched',mismatch.sum(),'max weight error at uncensored',
              abs((result[sl,9:]-refs[sl,9:])[refs[sl,0]!=1025]).max(),flush=True)
        assert not mismatch.any()


def pulse(root,seeds):
    record=np.load(root/'scalar.npz')
    keys=['pulse','reverse','fixed','zero','both','large','tiny']
    starts=[ac.initialize_scalar(seeds,k) for k in keys]
    w=th.tensor(np.concatenate([v[:,0] for v,m,j in starts]),requires_grad=True)
    shifts=th.tensor(np.concatenate([m for v,m,j in starts]))
    opt,clock=stepper(w)
    x,y=th.tensor(X/9),th.tensor(Y[0])
    # Zero-rate first gradient is exactly zero in real arithmetic.
    w.grad=-10*th.tensor(np.concatenate([v[:,1] for v,m,j in starts]))
    opt.step()
    clock.step()
    for age in range(1,4097):
        if age in (3,256,1024,2048,4096):
            for k,label in enumerate(keys):
                sl=slice(k*len(seeds),(k+1)*len(seeds))
                actual=w.detach()[sl]
                ref=th.tensor(record[label+str(age)][:len(seeds)])
                a=reduced(actual,x,shifts[sl])[0].numpy()
                b=reduced(ref,x,shifts[sl])[0].numpy()
                print('direct scalar',label,age,'strict16 raw/closed/mismatch',strict(a).all(1).sum(),
                      strict(b).all(1).sum(),(strict(a).all(1)!=strict(b).all(1)).sum(),
                      'choice agreement',np.mean(a.argmax(2)==b.argmax(2)),'max dW',float(abs(actual-ref).max()))
        if age==4096:
            break
        opt.zero_grad()
        ce(reduced(w,x,shifts)[0],y).backward()
        opt.step()
        clock.step()


def channels(root,seeds,variant):
    record=np.load(root/('variant.npz' if variant else 'channel.npz'))
    q,m,r,grid,d=ac.task(seeds,variant)
    tags=['pp','mm','pm','mp','gg','g0','kk']
    w=th.tensor(np.tile(q,(len(tags),1)),requires_grad=True)
    v=th.tensor(np.concatenate([d[k[0]] for k in tags]))
    u=th.tensor(np.concatenate([d[k[1]] for k in tags]))
    grid=np.tile(grid,(len(tags),1))
    x=np.tile(np.sign(X)[None],(len(grid),1,1)).astype(float)
    x[:,:,0]*=grid[:,0,None]
    x[:,:,2]*=np.where(abs(X[:,2])==5,grid[:,1,None],grid[:,2,None])
    x,y=th.tensor(x),th.tensor(Y[0])
    opt,clock=stepper(w)
    for age in range(4097):
        if age in (2048,4096):
            with th.no_grad():
                a=rank(w,x,v,u)[0].numpy()
                ref=th.tensor(np.concatenate([record[k+'_'+str(age)][:len(seeds)] for k in tags]))
                b=rank(ref,x,v,u)[0].numpy()
                for ids,label in zip(np.split(np.arange(len(w)),len(tags)),tags):
                    print('direct channel',variant,label,age,'raw/native/mismatch',strict(a[ids]).all(1).sum(),
                          strict(b[ids]).all(1).sum(),(strict(a[ids]).all(1)!=strict(b[ids]).all(1)).sum(),
                          'choice agreement',np.mean(a[ids].argmax(2)==b[ids].argmax(2)),
                          'max dW',float(abs(w[ids]-ref[ids]).max()),flush=True)
        if age==4096:
            break
        opt.zero_grad()
        ce(rank(w,x,v,u)[0],y).backward()
        w.grad=symmetry(w.grad)
        opt.step()
        clock.step()


def ordinary(root,seeds,age):
    native=np.load(root/'normal000.npz')
    w=th.tensor(np.repeat(np.load(root/'freeze.npz')['init'][:len(seeds)],3,0),requires_grad=True)
    opt,clock=stepper(w)
    rng=[np.random.default_rng([int(seed),4]) for seed in seeds]
    ids=th.arange(1024)
    for j in range(age):
        x=th.tensor(np.stack([s.standard_normal((3,1024)).T for s in rng]))
        k=x.abs().argsort(-1)
        pos=(x.prod(-1)>0).long()
        p=k[th.arange(len(x))[:,None],ids,pos]
        q=k[th.arange(len(x))[:,None],ids,1-pos]
        y=th.stack([p,q,x.argsort(-1)[:,:,1]],1)
        opt.zero_grad()
        z=full(w,x.repeat_interleave(3,0))[0]
        ce(z,y).backward()
        opt.step()
        clock.step()
        if j+1 in (4096,8192,16384):
            ref=np.stack([native[k+str(j+1)][:len(seeds)] for k in 'PQN'],1).reshape(-1,32)
            panel=np.random.default_rng(1996099).standard_normal((4096,3))
            a=logits(ref,panel).argmax(-1)
            b=full(w,th.tensor(panel))[0].detach().numpy().argmax(-1)
            print('direct Gaussian stock',j+1,'n',len(seeds),
                  'choice agreement',np.mean(a==b,axis=1),'max dW',abs(ref-w.detach().numpy()).max(),flush=True)


def replay(root,n):
    f=np.load(root/'freeze.npz')
    fixed=np.load(root/'fixed.npz')
    edits=np.load(root/'steer.npz')
    w=f['init'][f['B']]
    key=f['seeds'][f['B']]
    ids=np.arange(len(key)) if n is None else np.arange(min(n,len(key)))
    for tag,dose in [('F',1.),('F',-1.),('R',1.),('X',1.)]:
        sel=ids if tag=='F' or root.name=='pilot' else np.flatnonzero(key==1983735)
        name='P'+tag+str(int(dose))
        data,ev=ac.train(w[sel],(256,512,1024,8192),steer=512,dose=dose,normal=f[tag][sel])
        np.testing.assert_array_equal(edits[name+'ev'][sel],ev)
        for k,v in data.items():
            np.testing.assert_array_equal(edits[name+'_'+k][sel],v)
        print('identical replay',name,len(sel))
    for variant in (False,True):
        filename='variant' if variant else 'channel'
        num=(512 if variant else 1024) if n is None else n
        start=1998000 if root.name=='pilot' else (1990400 if variant else 1989300)
        record=np.load(root/(filename+'.npz'))
        q,m,r,g,d=ac.task(np.arange(start,start+num),variant)
        for name in ('pp','mm','gg'):
            v=np.zeros((len(q),3,25))
            v[:,0]=q
            en.channel(v,d[name[0]],end=4096,grid=g)
            np.testing.assert_array_equal(v[:,0],record[name+'_4096'][:num])
            print('identical replay',filename,name,num)
    start=1998000 if root.name=='pilot' else 1988200
    t=np.load(root/'scalar.npz')
    for name in ('fixed','pulse','reverse'):
        v,m,begin=ac.initialize_scalar(range(start,start+(n or 1024)),name)
        en.centered(v,m,end=4096,begin=begin)
        np.testing.assert_array_equal(v[:,0],t[name+'4096'][:len(v)])
        print('identical replay',name,len(v))


if __name__=='__main__':
    start=time.process_time()
    root=CACHE/sys.argv[1]
    pilot=root.name=='pilot'
    for key in sys.argv[2:]:
        n=4 if pilot else 64
        seeds=lambda s:np.arange(1998000,1998000+n) if pilot else np.arange(s,s+n)
        if key=='replay':
            replay(root,4 if pilot else None)
        if key=='pulse':
            pulse(root,seeds(1988200))
        if key=='channels':
            channels(root,seeds(1989300),False)
            channels(root,seeds(1990400),True)
        if key=='entrance':
            entrance(root,4 if pilot else 2000)
        if key=='ordinary':
            ordinary(root,seeds(1980000)[:1 if pilot else 2],4096 if pilot else 16384)
        print('CPU direct',key,time.process_time()-start,flush=True)
