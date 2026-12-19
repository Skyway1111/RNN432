"""Change each initial parameter one ulp, replay the same stream, measure divergence."""
from twice import *


def one(idx):
    d = load(ROOT/'tiny_start.npz')
    z = load(ROOT/'tiny_post.npz')
    seed = int(z['seed'][idx])
    state = d['start'][d['keep']][idx]
    assert seed==d['seeds'][d['keep']][idx]
    arms=('N','A','AN','AN-','AN+')
    raw=np.repeat(state[None],11,axis=0)
    ii=np.arange(10)
    raw[ii+1,0,ii]=np.nextafter(raw[ii+1,0,ii],np.inf)
    cases=np.tile(raw,(len(arms),1,1))
    cfg=np.array([['NDAPQ'.index(m),'NDAPQ'.index(v),r] for m,v,r in map(recipe,arms)],np.int32)
    cfg=np.repeat(cfg,11,axis=0)
    rng=np.random.default_rng([seed,1])
    data=[]
    for t in range(0,4096,256):
        path=np.empty((256,len(cases),10))
        step()(AGE+t,256,len(cases),rng.normal(size=(256,2,1024)),cases,cfg,path)
        data.append(path.reshape(256,len(arms),11,10))
    q=np.concatenate(data)
    np.testing.assert_array_equal(q[-1,:,0],z['st'][idx,[RULES.index(k) for k in arms],-1,0])
    diff=abs(q[:,:,1:]-q[:,:,:1]).max(3)
    print('ulp seed',seed,'age 64,256,1024,2048,4096 max over perturbations, last median, collapsed')
    for k,a in enumerate(arms):
        print(a,diff[np.array(TAPS)-1,k].max(1),np.median(diff[-1,k]),(diff[-1,k]==0).sum())
    return diff[np.array(TAPS)-1]


if __name__=='__main__':
    u = np.stack([one(i) for i in range(int(sys.argv[1]))])
    print('max and median-of-max across starts at +4096 N A AN AN- AN+',
          u[:,-1].max((0,2)),np.median(u[:,-1].max(-1),0))
