"""Free 16 other R weights during a bottom-mask edit. Prospective follow-up to lock.py."""
from time import process_time
import sys

import numpy as np
from archive import SEEDS,gather,validate
from az.field import unpack
from experiments.reversal import cases
from force import geometry
from lock import intervene,J
from measure import one
from predict import draws,NAMES
from spec import CACHE,FIRST,R,T0,load,rate,save

RULES=('lock','target','random','size','direct','opposite')


def evolve(g,p,source,m0=0,w0=0):
    x=np.zeros_like(source)
    m=m0
    for t in range(32):
        m=.9*m+.1*(source-(g@x[...,None])[...,0])
        x+=rate(T0+t)*(p*m-.001*(w0+x))
    return x


def forecast(seed,check):
    z=load('pred',seed)
    w,m,_=load('fork',seed)['row'].astype(float)
    g=geometry(unpack(w,16,10),draws(seed<FIRST)[2])
    f=z['parts'].sum(0)
    p=z['pre']
    np.testing.assert_allclose(evolve(g,p,f),z['delta'][J],atol=1e-12)
    # Native drift includes the homogeneous solution from m0 and decay of the fork weights.
    native=z['tracker'][NAMES.index('natural'),J]+evolve(g,p,np.zeros_like(w),-m,w)[R]
    g,p,f=g[R,R],p[R],f[R]
    mask=z['masks'][0]
    base=np.flatnonzero(mask)
    rest=np.flatnonzero(~mask)
    def restricted(ix):
        return evolve(g[ix[...,None],ix[...,None,:]],p[ix],f[ix]*mask[ix])
    locked=f[base]@restricted(base)
    ix=np.c_[np.broadcast_to(base,(len(rest),16)),rest]
    single=(f[ix]*restricted(ix)).sum(-1)-locked
    rank=np.random.default_rng(972873 if seed<FIRST else 973173).permutation(len(rest))
    adds=np.stack([np.argsort(v,kind='stable')[:16] for v in
                   (single,rank,-abs(w[R][rest]),-(f*f*p)[rest],-single)])
    both=np.c_[np.broadcast_to(base,(len(adds),16)),rest[adds]]
    release=np.zeros((len(RULES),256),bool)
    release[0,base]=True
    rows=np.arange(1,len(RULES))[:,None]
    release[rows,both]=True
    assert (release[1:].sum(1)==32).all()
    delta=np.zeros_like(release,dtype=float)
    delta[0,base]=restricted(base)
    delta[rows,both]=restricted(both)
    return save('estimate_release',seed,check,release=release,delta=delta,pred=delta@f,
                additive=locked+single[adds].sum(-1),native=native)


def run(seed,check):
    p=load('estimate_release',seed)
    arms=np.zeros((1,len(RULES),432),bool)
    arms[0,:,R]=p['release']
    z=intervene(seed,5,arms)
    scores=[]
    for k in range(2):
        q=cases(9,1,(972870 if seed<FIRST else 973170)+k,4096)
        def score(w):
            return np.array(one(w,(q,None,None,None,None,None),False)[:6])
        base=score(z['native'])
        scores.append([base-score(row) for row in z['final'][0]])
    return save('release',seed,check,**z,scores=np.stack(scores))


def report(n):
    import report as r
    p=gather('estimate_release',n)
    z=gather('release',n)
    validate('estimate_release',p)
    validate('release',z)
    rng=np.random.default_rng(973172)
    r.DRAWS=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=20000)])/n
    s=z['scores'].mean(1)
    y=s[:,:,0]
    print('\nRelease 16 other R coordinates while editing only the original bottom 16. N−edited +32, seed+5M.')
    print('rule, joint forecast, sum from singles, D R10 H L Pair old2H, negative D count')
    for i,key in enumerate(RULES):
        a=p['pred'][:,i].mean()
        b=p['additive'][:,i-1].mean() if i else a
        print(key,r.matrix([a,b,*s[:,i].mean(0)]),np.sum(y[:,i]<0))
    print('Descriptive overlap with target among the 16 released weights, lock-positive and arm-negative count')
    extra=p['release']&~p['release'][:,:1]
    for i,key in enumerate(RULES[1:],1):
        print(key,(extra[:,i]&extra[:,1]).sum(1).mean(),np.count_nonzero((y[:,0]>0)&(y[:,i]<0)))
    for i,key in enumerate(RULES):
        if i==1:
            r.line('speculative target D',y[:,i],0,'<')
        else:
            r.line('target minus '+key+' D (edited scores)',y[:,i]-y[:,1],.002 if i==2 else 0)
    for i in (1,4):
        r.line(RULES[i]+' minus random R10',s[:,2,1]-s[:,i,1])
        r.line(RULES[i]+' minus random H',s[:,2,2]-s[:,i,2])
    r.gain('joint vs sum from single D',p['pred'][:,1:],p['additive'],y[:,1:])
    r.gain('joint vs no release D',p['pred'][:,1:],p['pred'][:,:1],y[:,1:])
    r.gain('joint vs zero D',p['pred'],0.,y)
    motion=z['native'][:,None,R].astype(float)-z['final'][:,0,:,R]
    r.gain('joint motion vs zero',p['delta'].reshape(n,-1),0.,motion.reshape(n,-1))
    print('per panel target D',r.matrix(z['scores'][:,:,1,0].mean(0)))
    origin=gather('fork',n)['row'][:,0,R].astype(float)
    step=z['native'][:,R].astype(float)-origin
    rules=gather('pred',n)['tracker'][:,:,J]
    print('Total native R movement. Signs, cosine and gain vs zero for scaled forecasts.')
    for key in ('homogeneous+natural','natural','rawN','velocity','last32','weight','full'):
        x=p['native'] if key=='homogeneous+natural' else rules[:,NAMES.index(key)]
        r.line(key+' sign',r.signs(x,step),.6 if key=='homogeneous+natural' else None)
        r.line(key+' cosine',r.cos(x,step))
        if key in ('homogeneous+natural','natural','full'):
            r.gain(key+' gain',x,0.,step)
    ordinary=rules[:,NAMES.index('natural')]
    r.line('adding momentum and decay sign gain',r.signs(p['native'],step)-r.signs(ordinary,step))
    r.gain('adding momentum and decay MSE gain',p['native'],ordinary,step)
    r.line('forecast native |R| growth sign',r.signs(abs(origin+p['native'])-abs(origin),abs(step+origin)-abs(origin)))
    print('seed, forecast D and actual D on lock and target, released IDs')
    for i,seed in enumerate(SEEDS[:n]):
        print(seed,r.matrix([*p['pred'][i,:2],*y[i,:2]]),','.join(map(str,np.flatnonzero(
              p['release'][i,1]&~p['release'][i,0]))))


if __name__=='__main__':
    cmd,first,count,*args=sys.argv[1:]
    n=int(count)
    if cmd=='report':
        report(n)
    elif cmd=='freeze':
        assert not any((CACHE/f'release{s}.npz').exists() for s in SEEDS)
        validate('estimate_release',gather('estimate_release',n))
    else:
        for seed in range(int(first),int(first)+n):
            start=process_time()
            for name,fn in [('predict',forecast),('run',run)]:
                if cmd in (name,'all'):
                    print(name,seed,fn(seed,'--check' in args),round(process_time()-start,4),flush=True)
