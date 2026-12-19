"""Registered readout exchange scores. Every start contributes all three ages."""
from paired_ci import Votes
from pathlib import Path
import numpy as np
import sys
from time import process_time
ROOT=Path(__file__).resolve().parent
A='NFBOIMXPRSZGQW'
ON=A+'KY'
age=(1024,4096,8192)
def unpack(z):
    return [np.log(.001+z[...,5]),z[...,2],z[...,0],z[...,1]]
def centered(y):return y-y[...,:1]
def mean(y):return y.mean(tuple(range(y.ndim-1)))
def report(z,aux=False):
    np.set_printoptions(linewidth=200,precision=5,suppress=True)
    D=Votes(len(z['obs']),3469013)
    test=D.mean
    div=D.ratio
    names=ON
    i=names.index
    print('paired',len(z['obs']),'alternate panel',aux,A)
    nameset='LMNO'
    obs=z['obs'][:,:,-1]
    p=z['pred'][:,:,:,-1]
    L,J,w,q=unpack(obs)
    late=lambda x:x[:,1:]
    l,j,win,acode=map(late,[L,J,w,q])
    d=lambda x,k:x[...,i(k)]-x[...,0]
    def mse(x,arm,t='O',base='N'):
        return (x[...,i(arm)]-x[...,i(t)])**2,(x[...,i(base)]-x[...,i(t)])**2
    def r(x,arm,t='O',base='N'):
        num,den=mse(x,arm,t,base)
        return num.mean()/den.mean()
    def fit(title,x,arm,hi=None,t='O',base='N',lo=None):
        div(title,*mse(x,arm,t,base),lo,hi)
    test('P1 L O',d(l,'O'),hi=-1.35)
    test('P1 L F',d(l,'F'),lo=.20)
    test('P1 L early-late',d(L[:,0],'O')-d(l,'O').mean(1),lo=.6)
    for k,lim in [('M',.23),('I',.38)]:fit('P1 L '+k,l,k,lim)
    for k in 'FBG':fit('P1 L M/'+k,l,'M',.5,base=k)
    for k in 'RSZ':fit('P1 L I/'+k,l,'I',.8,base=k)
    test('P1 L X',d(l,'X'),lo=2)
    test('P1 L G',d(l,'G'),lo=-.7)
    for k,lim in [('M',.45),('I',.5)]:fit('P2 J '+k,j,k,lim)
    for k in 'FGRZ':fit('P2 J I/'+k,j,'I',.7,base=k)
    fit('P2 L W',l,'W',.5)
    fit('P2 J W',j,'W',.5)
    fit('P2 L Q',l,'Q',.6)
    fit('P2 L W early',L[:,0],'W',lo=.7)
    test('P2 O winner change',win[...,3]!=win[...,0],lo=.12)
    for label,x in [('L',l),('J',j)]:
        for k in 'PQW':fit(label+' '+k+'/I',x,k,base='I')
    print('accuracy measured with own native head unless marked K')
    ix=[0,3,-2,-1]
    more=z['more']
    for pos,(titre,x) in enumerate([('+256 at 8192',z['post'][:,-1,-1][:,ix]),('+1024 at 8192',more)]):
        print('reunited',titre,'N O K Y')
        u,b,c,v=unpack(x)
        print('winner change vs N',mean(c!=c[:,:1]),'vs K',mean(c!=c[:,2:3]),'assignment vs N',mean(v!=v[:,:1]),'vs K',mean(v!=v[:,2:3]))
        e=(b-b[:,2:3])**2
        print('E against K for J',e.mean(0)/e.mean(0)[0])
        if pos==0:
            test('P3 K winner change',c[:,2]!=c[:,0],lo=.11)
            test('P3 K mismatch Y-O',(c[:,3]!=c[:,2])*1.-(c[:,1]!=c[:,2]),hi=0.)
            div('P3 Y/N',e[:,3],e[:,0],hi=.40)
            div('P3 O/N',e[:,1],e[:,0],lo=.55)
            div('P3 Y/O',e[:,3],e[:,1],hi=.55)
        else:
            test('P3 K final assignment change',v[:,2]!=v[:,0],lo=.09)
            div('P3 Y/O final',e[:,3],e[:,1],hi=1.)
        for k in [1,2,3]:test(titre+' '+('NOKY'[k])+' winner change',c[:,k]!=c[:,0])
    arms=[i(k) for k in 'OIM']
    def cross(x,y,intercept=False):
        rem=lambda t:t.sum(0)-t
        sub=lambda t:rem(t)/(len(t)-1)
        meanx,meany=(sub(x),sub(y)) if intercept else (0.,0.)
        xy=rem(x*y)-(len(y)-1)*meanx*meany
        xx=rem(x*x)-(len(y)-1)*meanx*meanx
        return meany+(x-meanx)*xy/np.maximum(1.e-35,xx)
    for tag,m,cuts in [('L',0,[.35,.15]),('J',1,[.45,.15])]:
        t=late(centered(unpack(obs)[m]))[...,arms]
        guess=late(centered(unpack(p)[m]))[...,arms]
        err=(guess-t[:,:,None])**2
        div('P4 '+tag+' block 2',err[:,:,1],t*t,hi=cuts[0])
        div('P4 '+tag+' block 1',err[:,:,2],t*t,hi=cuts[1])
        if tag=='L':div('P4 L 2/4',err[:,:,1],err[:,:,0],hi=.8)
        step=late(centered(unpack(z['pred'][:,:,2,1])[m]))[...,arms]
        rival={'block4':guess[:,:,0],'mean':(t.sum(0)-t)/(len(t)-1),'single':step,'one rescaled':cross(step,t),
               'one affine':cross(step,t,True),'two rescaled':cross(guess[:,:,1],t),'one shrink':cross(guess[:,:,2],t)}
        for label,y in rival.items():div(tag+' '+label,(t-y)**2,t*t)
    hit=late(p[:,:,2,:,0])[...,arms]==win[...,arms]
    copy=late(p[:,:,2,:1,0])==win[...,arms]
    test('P4 full-step winner',hit,lo=.8)
    test('P4 winner vs predicted N',hit*1.-copy,lo=.08)
    test('winner vs actual N',hit*1.-(win[...,:1]==win[...,arms]))
    test('predicted sign match',late(p[:,:,2,:,1])[...,arms]==acode[...,arms])
    print('late by arm',A)
    for val,label in [(l,'L'),(j,'J')]:
        print(label,'mean',mean(centered(val)),'E',np.round([r(val,k) for k in A],5))
    print('late winner disagrees with O',mean(win!=win[...,3:4]))
    print('late assignment differs from O',mean(acode!=acode[...,3:4]))
    for t,a in enumerate(age):
        print('age',a,A)
        for val,lbl in [(L,'L'),(J,'J')]:
            print(lbl,'mean',mean(centered(val[:,t])),'E',np.round([r(val[:,t],k) for k in A],5))
        print('winner switch',mean(w[:,t]!=w[:,t,:1]),'pair stays positive',mean(obs[:,t,:,14]))
        print('signed change',mean(q[:,t]!=q[:,t,:1]))
        print('acc shift',mean(centered(z['ac'][:,t,-1])),'K−N',np.mean(z['acc1'][:,t,-1]-z['ac'][:,t,-1,0]))
        for j0,stop in enumerate((128,256)):
            y=z['post'][:,t,j0]
            print('after',stop,'winner change',mean(y[...,0]!=y[:,:1,0]),'acc shift',mean(centered(z['rc'][:,t,j0])))
        if t==2:print('final acc shift',mean(centered(z['ta'])))
    if not aux:
        print('dose and orthogonality',A)
        dose=z['dose']
        for group in (dose[:,:1],dose[:,1:]):
            print('preconditioned',mean(group[...,1]),'realized',mean(group[...,6]))
            print('off rank at+0,15,63',*[mean(group[:,:,t,:,4]) for t in (0,15,63)])
        for k in 'PRSZG':
            c=dose[...,i(k),1];x=dose[...,i('O' if k=='G' else 'I'),1]
            print('match',k,'unavailable',np.sum((c==0)&(x!=0)),'absolute',abs(c-x).max(),'relative',np.max(abs(c-x)/np.maximum(x,1e-14)))
        print('calibration quantiles',np.quantile(z['coef'],[0,.5,.95,.99,1]))
    D.tally()

def merge(rows):
    return {k:np.stack([row[k] for row in rows]) for k in rows[0]}
def loadone(f,o,other=False):
    from hold import measure,extra
    s,a=int(f['seed']),int(f['age'])
    assert o['seed']==s and o['age']==a
    np.testing.assert_array_equal(f['q'],o['q'])
    orig={k:o[k] for k in ['obs','ac','post','rc','acc1','coef','q','dose']}
    orig.update(pred=f['pred'])
    if a==8192:orig.update(more=o['more'],ta=o['ta'])
    if not other:return orig
    x=np.random.default_rng([3469012,s,a]).normal(size=(2048,10))
    assay=lambda w:measure(w,f['u'],f['q'],x)
    # Independent evaluation panel. Only the forecast taps used in tests need rescoring.
    c=orig['pred'].copy()
    c[:,:]=np.nan
    c[:,-1]=assay(f['W'][:,-1,:,None,:])[0]
    c[2,1]=assay(f['W'][2,1,:,None,:])[0]
    obs,ac=assay(o['cut'])
    post,rc=assay(o['end'])
    orig.update(obs=obs,ac=ac,post=post,rc=rc,acc1=extra(o,x),pred=c)
    if a==8192:
        more,ta=assay(o['tail'])
        orig.update(more=more,ta=ta)
    return orig
def gather(s,other=False):
    from hold import path
    q=[]
    for a in age:
        f=dict(np.load(path('f',s,a)))
        o=dict(np.load(path('o',s,a)))
        q.append(loadone(f,o,other))
    more,ta=q[2].pop('more'),q[2].pop('ta')
    return dict(**merge(q),more=more,ta=ta)
def collect(other):
    from hold import lock,HELD,SEEDS
    assert lock('f')==(HELD/'lock').read_text().strip()
    print('locks',lock('f'),lock('o'),flush=True)
    z=merge([gather(s,other) for s in SEEDS])
    report(z,other)
    if not other:np.savez_compressed(ROOT/'compact.npz',**z)
def mock():
    rng=np.random.default_rng(47)
    n=96
    def z(*shape):return rng.uniform(size=(n,*shape))
    def t(*shape):
        y=z(*shape,16)
        y[...,0]=rng.integers(0,16,y[...,0].shape)
        y[...,1]=rng.integers(-1,2,y[...,0].shape)
        return y
    d=dict(obs=t(3,5,14),pred=t(3,3,5,14),post=t(3,2,16),more=t(4),ac=z(3,5,14),acc1=z(3,5),rc=z(3,2,16),ta=z(4),dose=z(3,64,14,7),coef=z(3))
    report(d)
if __name__=='__main__':
    if 'check' in sys.argv:mock()
    else:collect('alternate' in sys.argv)
