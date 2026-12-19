"""Secondary P7 after the beta contrast miss. Only vary inherited momentum normal to ν."""
import argparse

import numpy as np

from acquire import digest, history, prefix, run, step
from common import AGE, ARMS, CACHE, HERE, SIG, canon, decode, eligible, geometry, rate
from forecast import forecast
from law import FACTOR, basis, hess_vec, mv, outer, transpose
from score import Tests, corr, loss

GROUPS=['LD','L','D','N']
CASES=[(name,g) for name in GROUPS for g in ([0,1,2,-1] if name=='LD' else [0,1,2])]
CFG=np.array([ARMS[n] for n,g in CASES])
GAMMA=np.array([g for n,g in CASES])
FILES=['memory.py','p7.txt','memory-cut.npz']


def raw(grad,perm,square=False):
    r=np.column_stack([grad[:,:2] if square else grad[:,:2]*SIG,grad[:,4:],
                       grad[:,2:4] if square else grad[:,2:4]*SIG,
                       grad[:,2:4] if square else -grad[:,2:4]*SIG])
    return np.take_along_axis(r,perm,axis=1)


def initialize(cut):
    x,m,v,_,perm=decode(cut)
    S,c,*_=geometry(x)
    D=FACTOR/(np.sqrt(v/(1-.999**AGE))+1.e-8)
    K,J,G,dual=basis(x,D)
    normal=mv(dual,m)
    projected=raw(mv(transpose(J),normal),perm)
    out=np.repeat(cut[:,None],len(CASES),axis=1)
    out[:,:,1]+=(GAMMA-1)[None,:,None]*projected[:,None]
    np.testing.assert_array_equal(out[:,1],cut)
    np.testing.assert_allclose(out[:,0,1]+out[:,2,1],2*cut[:,1],atol=1.e-16)
    actual=decode(out)[1]
    np.testing.assert_allclose(actual@transpose(dual),GAMMA[None,:,None]*normal[:,None],atol=1.e-16)
    return out


def pulse(state,beta):
    x,m,v,_,perm=decode(state)
    S,c,*_=geometry(x)
    D=FACTOR/(np.sqrt(v/(1-.999**AGE))+1.e-8)
    K,J,G,dual=basis(x,D)
    kappa=1/(8*np.sqrt(np.pi)*S)
    z=S*(c-SIG)
    p=mv(dual,m)
    delta=np.zeros_like(v)
    total=np.zeros_like(G)
    for j in range(256):
        total+=outer(z,z)
        g=kappa*mv(transpose(J),z)
        delta+=.001*(g*g-delta)
        p=beta*p+(1-beta)*kappa*z
        z-=rate(AGE+j)*mv(G,p)
    drag=kappa*(hess_vec(x,total@dual)-.5*K*np.trace(total,axis1=1,axis2=2)[:,None]/S)
    boosted=state.copy()
    boosted[:,2]+=raw(delta/.999**256,perm,True)
    curved=boosted.copy()
    curved[:,1]+=raw(drag*(1-beta)/beta,perm)
    return delta,boosted,curved


def predict(folder,seeds):
    from az.tiny import initial
    W=np.array([initial(int(s)) for s in seeds])
    cut=np.array(run(zip(seeds,W),prefix))
    ok=eligible(canon(cut[:,0]))
    state=initialize(cut[ok]).reshape(-1,3,10)
    cfg=np.tile(CFG,(sum(ok),1))
    delta,boosted,curved=pulse(state,cfg[:,1:2])
    data={}
    pack=lambda x:x.reshape((sum(ok),len(CASES))+x.shape[1:])
    for name,state0 in [('original',state),('preload',boosted),('drag',curved)]:
        res=forecast(state0,cfg)
        data[name]=pack(res['weights'][:,-1])
        data[name+'_failed']=pack(res['failed'][:,-1])
        if name=='original':
            data['base_v']=pack(res['v'][:,1])
            data['pulse_v']=pack(res['v'][:,1]+delta)
        print(name,'flags',res['failed'][:,-1].sum(),flush=True)
    out=folder/'memory-cut.npz'
    np.savez_compressed(out,seeds=seeds,initial=W,cut=cut,ok=ok,**data)
    print('P7 pre',sum(ok),'of',len(seeds),digest(out))


def train(job):
    seed,state=job
    rng=np.random.default_rng([seed,1])
    h=history(len(CASES),AGE)
    skip=np.zeros(len(CASES))
    for t in range(0,4096,256):
        X=rng.standard_normal((256,2,1024))
        sums,_=step(state,CFG,AGE+t,h,X,X)
        skip+=sums[:,14]+sums[:,16]
        if not t: v=decode(state)[2].copy()
    return v,state,skip


def post(folder):
    p=np.load(folder/'memory-cut.npz')
    seeds=p['seeds'][p['ok']]
    v,states,skips=map(np.array,zip(*run(zip(seeds,initialize(p['cut'][p['ok']])),train)))
    out=folder/'memory-post.npz'
    np.savez_compressed(out,seeds=seeds,v=v,state=states,flags=skips)
    print('P7 post',len(seeds),'SHA256',digest(out))


def score(folder):
    p=np.load(folder/'memory-cut.npz')
    q=np.load(folder/'memory-post.npz')
    np.testing.assert_array_equal(p['seeds'][p['ok']],q['seeds'])
    check=train((q['seeds'][0],initialize(p['cut'][p['ok']][:1])[0]))
    np.testing.assert_array_equal(check[1],q['state'][0])
    print('P7 fresh cohort',p['seeds'][[0,-1]],'eligible',len(q['seeds']),'of',len(p['seeds']),
          'orientation losses or disabled',q['flags'].sum(),'forecast flags',
          [int(p[n+'_failed'].sum()) for n in ('original','preload','drag')])
    T=Tests(len(q['seeds']))
    V=np.log(q['v'])
    h=np.log(p['pulse_v'])
    y=q['state'][:,:,0]
    mag=lambda z:geometry(canon(z))[0][:,:,0]
    S=mag(y)
    T.add('P7 LD log v1/v0',V[:,1]-V[:,0],lo=.12)
    T.add('P7 LD log v2/v0',V[:,2]-V[:,0],lo=.32)
    T.add('P7 LD log v1/v-1',V[:,1]-V[:,3],lo=-.09,hi=.09)
    T.add('P7 D log v1/v0',V[:,8]-V[:,7],hi=.04)
    d=lambda a:a[:,1:3]-a[:,0:1]
    T.mse('P7 LD pulse log v MSE',d(h)-d(V),d(V),.4)
    T.add('P7 LD S0-S1',S[:,0]-S[:,1],lo=2.)
    T.add('P7 LD S0-S2',S[:,0]-S[:,2],lo=5.)
    T.add('P7 LD S1-S-1',S[:,1]-S[:,3],lo=-1.2,hi=1.2)
    T.add('P7 D S0-S1',S[:,7]-S[:,8],hi=.7)
    T.mse('P7 LD preload ten-W MSE',d(p['preload'])-d(y),d(y),.65)
    T.add('L S0-S1',S[:,4]-S[:,5])
    T.add('N S0-S1',S[:,10]-S[:,11])
    T.report(folder==HERE)
    print('Ordered as no normal momentum, original, double, then reversed if present')
    for name in GROUPS:
        i=np.array([j for j,(n,_) in enumerate(CASES) if n==name])
        change=lambda x:x[:,i[1:3]]-x[:,i[:1]]
        print(name,'+256 log v contrasts observed, pulse',change(V).mean((0,2)),change(h).mean((0,2)))
        print(name,'+256 log v MSE, correlation',loss(change(h)-change(V),change(V)),corr(change(h),change(V)))
        print(name,'+4096 mean S observed',S[:,i].mean(0))
        for k in ['original','preload','drag']:
            a=change(p[k])
            print(name,k,'mean S',mag(p[k])[:,i].mean(0),'W contrast MSE and corr',loss(a-change(y),change(y)),corr(a,change(y)))
    print('P7 exact replay all doses first start.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['pre','post','score'])
    p.add_argument('--held',action='store_true')
    a=p.parse_args()
    folder=HERE if a.held else CACHE
    if a.phase=='pre':
        if a.held and (folder/'memory-cut.npz').exists(): raise FileExistsError('locked cut')
        predict(folder,np.arange(2264000,2264160) if a.held else np.arange(2279300,2279308))
        if a.held:
            (folder/'memory-seal.txt').write_text(''.join(f'{digest(folder/name)}  {name}\n' for name in FILES))
    elif a.phase=='post':
        if a.held:
            if (folder/'memory-post.npz').exists(): raise FileExistsError('post already exists')
            for line in (folder/'memory-seal.txt').read_text().splitlines():
                expected,name=line.split()
                assert digest(folder/name)==expected
        post(folder)
    else:
        score(folder)
