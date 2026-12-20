"""Does the grouping need to privilege the first positive lower value?"""
from score import *

def compare(w,c,p):
    last,cost=estimate(w,c,4,2,'near',None,7)
    nointeraction=p[IDX['splitX']]+p[IDX['early']]-p[IDX['near4']]
    return dict(latest=cond(last,c),charge=cost[:,:3].sum(1),add=cond(np.clip(nointeraction,0,1),c),
                changed=np.mean((nointeraction<0)|(nointeraction>1)))

def smoke():
    b,j,s,w,c=next(cases(True))
    p=[estimate(w,c,4,parts,'near',None,policy)[0] for parts,policy in [(1,0),(2,0),(1,6)]]
    f=np.zeros((len(METHODS),len(c),7,3))
    f[IDX['near4']:IDX['early']+1]=p
    d=compare(w,c,f)
    print('group control smoke',*[np.mean(x) for x in d.values()])
    assert abs(d['latest']-d['add']).max()>0

def predict():
    h=hashlib.sha256()
    start=time.perf_counter()
    data=[]
    for i,(b,j,s,w,c) in enumerate(cases()):
        with np.load(loc('forecast',i)) as f:
            np.testing.assert_array_equal(f['c'],c)
            d=compare(w,c,f['p'])
        hash_data(h,d)
        data.append(d)
        if (i+1)%36==0: print('control',i+1,round(time.perf_counter()-start,2),h.hexdigest())
    np.savez(TMP/'contrast.npz',**{k:np.stack([d[k] for d in data]) for k in data[0]})

def info(path=TMP):
    z=dict(np.load(path/'contrast.npz'))
    a=dict(np.load(path/'summary.npz'))
    e=a['est'].astype(float)
    c=a['c']
    u=ndtr(-c[...,5:2:-1])
    bmass=-np.diff(np.concatenate([u,np.zeros_like(u[...,:1])],axis=-1),axis=-1)/u[...,:1]
    r=(a['count'].astype(float).mean(-2)/NHALF*bmass[:,:,None,None]).sum(-1)
    p=e[:,:,:,P]
    pr=np.stack([p,z['latest'].reshape(p.shape),z['add'].reshape(p.shape)],-2)
    mac=np.stack([a['mac'][:,:,:,P],z['charge'].reshape(p.shape),a['mac'][:,:,:,4:7].sum(3)+63],-2)
    risk=(pr-r[:,:,:,0:1])*(pr-r[:,:,:,1:])
    bias=pr-r.mean(3)[:,:,:,None]
    v=np.stack([risk.mean(-1),bias.mean(-1),outer(bias),mac.mean(-1)],axis=-1)
    t=sample_means(v,weights())
    ratios=t[...,0:1,0]/t[...,1:,0]
    b=limits(ratios)
    print('Exploratory, direct comparison with latest positive lower and cellwise clipped additive contrast (splitX + early - near4).')
    print('Mean fraction clipped',z['changed'].mean())
    for s,sigma in enumerate(SCALES):
        for k,name in enumerate(['pair','latest','add']):
            print(sigma,name,'MSE,bias,bias2,work',fmt(t[0,s,k]))
            if k: print('pair/'+name,'MSE, marginal and joint intervals',fmt(b[s,k-1]))

def timed():
    prewarm()
    times=[]
    for index,(b,j,s,w,c) in enumerate(cases()):
        if j>=2: continue
        with np.load(loc('forecast',index)) as f,np.load(loc('reference',index)) as t:
            n=64
            ids=c[:n]
            cost=f['mac'][P,:n]
            def elapsed(fn):
                start=time.perf_counter()
                fn()
                return (time.perf_counter()-start)/n
            second=np.median([[elapsed(lambda:cond(reuse(w,ids)[0],ids)),
                        elapsed(lambda:cond(hard(w,ids,cost,rng(5454100+b,j,s,1))[0],ids)),
                        elapsed(lambda:cond(point(w,ids,cost,rng(5454100+b,j,s,0))[0],ids))]
                               for _ in range(3)],axis=0)
            main,fresh,packed=timing(w,ids,rng(5456300+b,j,s))
            y,z=[cond(x,ids) for x in t['count'][:,:n]/NHALF]
            var=.5*(y+z)-y*z
            err=(cond(f['p'][P,:n],ids)-y)*(cond(f['p'][P,:n],ids)-z)
            times.append([main,fresh,packed,*second,err.mean(),(var/np.floor(672*main/fresh)).mean(),
                          (var/np.floor(672*main/packed)).mean()])
    np.save(TMP/'timed.npy',times)
    clock_summary(np.array(times))

def clock_summary(times):
    print('Exploratory warmed CPU per context, 3 repeats of 64 contexts for 2 directions/base, conditional on hardware load.')
    print('pair fresh672 packed672 s4 live points (us), pair MSE, fresh and packed matched MSE then ratios.')
    for s,sigma in enumerate(SCALES):
        a=times[s::2]
        v=a[:,6:].mean(0)
        print(sigma,fmt(np.r_[np.median(a[:,:6],axis=0)*1e6,v,v[0]/v[1:]]))

if __name__=='__main__': globals()[sys.argv[1]]()
