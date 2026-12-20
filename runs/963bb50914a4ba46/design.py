"""Build every permutation without training on, or reading scores from, the target."""
from concurrent.futures import ThreadPoolExecutor
from time import thread_time
import json, sys
from common import *

def forecasts(i,x,v,ref,upper):
    t=thread_time()
    s=initial(KEY+i)
    f=np.stack([s,s])
    for w,rows in zip(f,v):
        train(w,0,rows)
    p=(pressure(f[0],x)+pressure(f[1],x))*.5
    data=dict(index=i, w0=digest(s), forecast=digest(f), own=save_mask(f'o{i}',pack(p-ref)))
    data['own_cpu']=thread_time()-t
    if upper:
        t=thread_time()
        data['w0order']=save_mask(f'w{i}',pack(pressure(s,x)))
        data['w0_cpu']=thread_time()-t
        t=thread_time()
        train(s,0,x[:FORK])
        data['upper_prefix']=digest(s)
        data['upper']=save_mask(f'u{i}',pack(pressure(s,x)-ref))
        data['upper_cpu']=thread_time()-t
    return data, f[:,0].copy()

def controls(x,ref):
    start=cpu()
    masks={'r':pack(ref)}
    a,b=x[EARLY],x[RESERVE]
    masks['x']=np.packbits(a[:,9]<b[:,9],axis=1)
    masks['s']=np.random.default_rng(5604100).integers(0,256,(LENGTH,128),dtype='u1')
    def keys(rows):
        gap=np.empty((LENGTH,1024),np.float32)
        label=np.empty_like(gap)
        for j in range(0,len(rows),128):
            block=rows[j:j+128].transpose(0,2,1)
            ix=block.argsort(axis=-1,stable=True)[...,-3:]
            c,s,m=np.take_along_axis(block,ix,axis=2).transpose(2,0,1)
            gap[j:j+128]=-np.minimum(m-s,s-c)/np.sqrt((block**2).sum(axis=-1))
            label[j:j+128]=ix[...,1]
        return gap,label
    for k,left,right in zip(('g','l'),keys(a),keys(b)):
        masks[k]=np.packbits(left<right,axis=1)
    return dict(cpu=cpu()-start,**{k:save_mask(k,m) for k,m in masks.items()})

def design(n=N,d=CONTROL,begin=0):
    assert 0<n<=N and n%2==0
    x=gen(5602000,POOL)
    v=[gen(k,FORK) for k in (5601000,5601001)]
    print('pool',digest(x),'virtual',*[digest(u) for u in v],'setup',cpu(),flush=True)
    def reference(j):
        w=initial(5604000+j)
        train(w,0,v[j%2])
        return w[0].copy()
    start=cpu()
    with ThreadPoolExecutor(2) as workers:
        if begin:
            ref=np.load(cache/"ref.npy")
        else:
            rv=np.stack(list(workers.map(reference,range(16))))
            ref=sum(pressure(s,x) for s in rv)/len(rv)
            print('reference',digest(rv),digest(ref),'cpu',cpu()-start,flush=True)
            np.save(cache/'refw',rv)
            np.save(cache/'ref',ref)
            print('controls',json.dumps(controls(x,ref)),flush=True)
        def run(i):
            data,f=forecasts(i,x,v,ref,i<d)
            np.save(cache/f'vf{i}',f)
            return data
        for data in workers.map(run,range(begin,n)):
            print(json.dumps(data),flush=True)
    print('total',cpu(),flush=True)

if __name__=='__main__':
    design(*map(int,sys.argv[1:]))
