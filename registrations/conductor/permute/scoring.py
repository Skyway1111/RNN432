"""Five-block partial exchange. Each start contributes equally to inference."""
import sys
import numpy as np
from cube import out,basis
from collect import N,levels,taps
from pathlib import Path
from functools import cache
names=['leverage','increment','pulse','veto','input','self','prob','row']
bits=np.array([1,2,4,8,16])
coef=basis()/32
indices=np.stack([np.arange(16),np.r_[0,16:31]])
odd=np.array([k.bit_count()%2==1 for k in range(32)])
multi=np.array([k.bit_count()>1 for k in range(32)])
def read():
    rows=[dict(np.load(out/'cases'/f'{i}_assay.npz')) for i in range(N)]
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}
def qid(z,p):
    k=(...,)+(None,)*(z.ndim-2)
    return (z==p[...,0][k]).astype(float)-(z==p[...,1][k])
def full(x,sign=-1):
    y=x[...,indices]
    return np.concatenate([y,sign*y[...,::-1]],-1)
def allids(z,p):
    h=z[...,indices]
    return np.concatenate([h,np.where(h==p[...,None,None,None,0],p[...,None,None,None,1],np.where(h==p[...,None,None,None,1],p[...,None,None,None,0],h))[...,::-1]],-1)
@cache
def boots(n):
    rng=np.random.default_rng(885410)
    return rng.multinomial(n,np.full(n,1/n),size=20000).astype(float)/n
def pool(u):return np.asarray(u,float).reshape(len(u),-1).mean(-1)
def stats(u,v=None):
    z=pool(u)
    s=boots(len(z))
    y=pool(v) if v is not None else np.ones(len(z))
    return np.r_[z.mean()/y.mean(),np.quantile((s@z)/np.maximum(s@y,1.e-15),[.025,.975])]
def display(y):return '%.5f [%.5f,%.5f]'%tuple(y)
def ci(u,v=None):return display(stats(u,v))
def f1(q0,q1,h0,h1):
    a=q0!=q1;b=h0!=h1
    ok=(q0==h0)&(q1==h1)&a
    return 2.*ok,1.*a+1.*b

def score(d,primary=True):
    tests=[]
    def check(label,u,cut,v=None):
        e=stats(u,v)
        ok=e[1]>cut
        tests.append(ok)
        print('PASS' if ok else 'MISS',label,display(e),'>',cut)
    p=d['q']
    ok=d['valid']
    bad=d['fail']
    fail=full(bad.astype(float),1).astype(bool) | (~ok[...,None,None,None])
    ids=d['top'] if primary else d['alt']
    y=qid(ids,p)
    z=full(y)
    pred=d['pred']
    x=qid(pred,p)
    h=full(x[...,1])
    rids=allids(ids,p)
    forecast_ids=allids(pred[...,1],p)
    hit=~fail & (h==z) & (forecast_ids!=-2)
    acc=full(d['accuracy'],1)
    b=z@coef
    bf=h@coef
    power=b*b
    single=power[...,bits]
    np.testing.assert_array_equal(b[...,~odd],0.)
    np.testing.assert_allclose(power.sum(-1),(z*z).mean(-1))
    assert np.array_equal(qid(rids,p),z)
    print('starts and valid cuts',len(z),ok.sum(),ok.size,'numerical failures',bad.sum(),'times',[0,*taps])
    print('raw, normalized. A I C D O powers, high order, total. row=0 64 256 1024')
    for k in range(2):
        for age,label in [(slice(None),'pool'),*enumerate(levels)]:
            m=power[:,age,...,k,:].reshape(-1,4,32).mean(0)
            print(k,label,np.c_[m[:,bits],m[:,multi].sum(-1),m.sum(-1)].round(4))
    g=single[...,1,:]
    jump=g[:,:,-1]-g[:,:,0]
    check('I power drops',-jump[...,1],.15)
    for a,th in [(4,.035),(2,.045),(0,.012)]:check('AICDO'[a]+' power rises',jump[...,a],th)
    check('older vs younger O',g[:,2,-1,4]-g[:,0,-1,4],.02)
    gap=single[...,0,0]-single[...,1,0]
    check('immediate direct strength gap',gap[:,:,0],.08)
    check('gap closes',gap[:,:,0]-gap[:,:,-1],.035)
    check('higher orders',power[:,:,-1,1][:,:,multi].sum(-1),.12)
    pairs=d['extra'].astype(int)
    row,col=np.indices(pairs.shape)
    def pick(a):return y[row,col,:,a]
    comp=np.stack([y[:,:,:,31]+y[:,:,:,15],y[:,:,:,32]+y[:,:,:,0],y[:,:,:,33]+pick(pairs),y[:,:,:,34]+y[:,:,:,30],y[:,:,:,35]+pick(15+pairs)],axis=-1)!=0
    print('complement q mismatch raw O,full,random,normalized O,random\n',comp.mean((0,1)).round(5))
    print('explicit O, full, normalized O changes vs native\n',(y[...,[31,32,34]]!=y[...,0:1]).mean((0,1)).round(5))
    q=z[:,:,-1,1]
    for bit,t in [(16,.13),(1,.09)]:
        mod=q!=q[...,np.arange(32)^bit]
        check('changed normalized '+str(bit),mod,t)
        check('vs twice numerical '+str(bit),mod.mean(-1)-2*comp[:,:,-1,3:].mean(-1),0.)
        print('ordinary change',bit,ci(q[...,bit]!=q[...,0]),'accuracy',ci(acc[:,:,-1,1,bit]-acc[:,:,-1,1,0]))
    print('changes in assignment and accuracy by block in random context')
    for k in range(2):
        for bit in bits:
            print(k,bit,'q',(z[...,k,:]!=z[...,k,np.arange(32)^bit]).mean((0,1,3)).round(4),
              'accuracy abs',abs(acc[...,k,:]-acc[...,k,np.arange(32)^bit]).mean((0,1,3)).round(5))
    for t in [0,1,2,3]:
        print('t',t,'mean accuracy ordinary',round(acc[:,:,t,0,0].mean(),5),'under exchange',acc[:,:,t].mean((0,1,3)).round(5),'q signed and all ids',hit[:,:,t].mean((0,1,3)).round(5),((rids==forecast_ids)&~fail)[:,:,t].mean((0,1,3)).round(5))
    print('A intervention vs scale alone vs input moments alone vs unedited')
    for j in [16,36,37]:
        print(j,'q change',(y[...,j]!=y[...,0]).mean((0,1)).round(4),'A equiv',(y[...,j]==y[...,16]).mean((0,1)).round(4),'accuracy difference',(d['accuracy'][...,j]-d['accuracy'][...,0]).mean((0,1)).round(6))
    print('q agreement across measurement panels',np.mean(d['top']==d['alt'],axis=(0,1,3)),np.mean(qid(d['top'],p)==qid(d['alt'],p),axis=(0,1,3)))
    e=z[:,:,-1]
    init=z[:,:,0]
    final_hit=hit[:,:,-1].astype(float)
    check('balanced forecast',final_hit,.64)
    check('vs measured persistence',final_hit-(init==e),.09)
    contrasts={'input':.12,'veto':.08,'self':.08,'row':.08}
    print('baseline agreement signed, exact id, balanced-field signed')
    for j,label in enumerate(names):
        cut=full(x[:,:,0,:,j])
        now=full(x[:,:,-1,:,j])
        ctr=(cut==e)&~fail[:,:,-1]
        print(label,ci(ctr),ci(allids(pred[...,j],p)[:,:,0]==rids[:,:,-1]),ci(now==e))
        if label in contrasts:check('vs '+label,final_hit-ctr,contrasts[label])
    a,b=f1(init,e,h[:,:,0],h[:,:,-1])
    check('exact sign change F1',a,.45,b)
    print('F1 knowing old',ci(*f1(init,e,init,h[:,:,-1])))
    pair=e[...,0:1]
    swap=np.where((init!=0)&(init[...,0:1]!=0),init*init[...,0:1],1)
    print('ordinary transfer, direct copy, oracle majority',ci(swap*pair==e),ci(pair==e),ci(np.stack([(e==v).mean(-1) for v in [-1,0,1]],-1).max(-1)))
    rank=np.stack([e*coef[:,j]*32 for j in bits],axis=-1)
    print('oracle single-block best',ci(np.stack([(rank==v).mean(-2) for v in [-1,0,1]],-1).max((-1,-2))))
    diff=abs((bf[:,:,-1]**2)[...,bits]-single[:,:,-1]).sum(-1)
    base=abs(single[:,:,0]-single[:,:,-1]).sum(-1)
    print('singleton summed absolute error vs persistence',ci(diff),ci(base),ci(diff,base))
    for k,age in enumerate(levels):
        print('age',age,'q',ci(final_hit[:,k]),'persistence',ci(init[:,k]==e[:,k]),'F1',ci(*f1(init[:,k],e[:,k],h[:,k,0],h[:,k,-1])))
    print('passed',sum(tests),'of',len(tests),flush=True)

def smoke():
    rng=np.random.default_rng(173)
    n=8;size=(n,3,4,38)
    d=dict(q=np.tile([0,1],(n,3,1)),valid=np.ones((n,3),bool),extra=rng.integers(1,14,(n,3)),fail=np.zeros(size,bool),pred=rng.integers(0,4,(*size,8)),accuracy=rng.random(size),top=rng.integers(0,4,size),alt=rng.integers(0,4,size))
    score(d)
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    elif sys.argv[1]=='held':
        d=read()
        for k in [True,False]:
            print('PRIMARY' if k else 'SECOND PANEL')
            score(d,k)
