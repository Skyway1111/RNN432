"""Split reciprocal restoration into two direct weight edits and a logit-preserving change."""
from archive import *
from report import estimate

ROLES = ['A','C','AC','O','J','G','clipAC','clipG']
N = NAMES.index('N')
S = NAMES.index('S')


def alignment(z,main):
    k,p=z['k'],z['p']
    n=len(main['seed'])
    w=main['warm'][:,[N,S],0,:2]
    ix=np.flatnonzero((p[:n,None,None]*w>0).all((1,2)))
    return ix,k[:n]


def edits(pair,k):
    """Rows S receiving N, N receiving S. The optimizer state stays with its recipient."""
    j,c,K=1-k,3+k,2+3*k
    outputs=[]
    for role in ROLES:
        for origin in [1,0]:
            z=pair[origin].copy()
            w,other=z[0],pair[1-origin,0]
            scale=other[j]/w[j]
            old=w[c]*max(0.,w[j]/w[k])
            assert scale>0 and w[j]/w[k]>0
            if role.startswith('clip'):
                scale=np.clip(scale,.25,4.)
                w[j]*=scale
            elif role!='C':
                w[j]=other[j]
            if role!='A':
                w[c]=other[c]
            w[K]+=old-w[c]*max(0.,w[j]/w[k])
            if role in ['O','G','clipG']:
                w[[6+j,8+j]]/=scale
            if role in ['J','G','clipG']:
                w[3+j]*=scale
            outputs.append(z)
    result=np.stack(outputs).reshape(len(ROLES),2,3,10)
    np.testing.assert_array_equal(result[2],exchange(pair,k)[:2])
    np.testing.assert_array_equal(result[:,:,1:],np.broadcast_to(pair[None,::-1,1:],result[:,:,1:].shape))
    return result


def validate(pair,changed,k,seed):
    x,y=np.hstack((rng(seed,6).standard_normal((2,2048)),np.array([[0,1,1,-1,-1,0],[1,0,1,-1,0,-1]])))
    def predict(arr):
        w=arr[...,0,:].reshape(-1,10)
        f=w[:,:2,None]
        h=w[:,2:6].reshape(-1,2,2)@np.maximum(0,x*f)+y*f
        out=w[:,6:].reshape(-1,2,2)@np.maximum(h,0)
        return h[:,k],out
    base,logits=predict(pair[::-1])
    h,out=predict(changed)
    h=h.reshape(len(ROLES),2,-1)
    out=out.reshape(len(ROLES),2,2,-1)
    err=np.array([np.max(abs(h-base)/(1+abs(base))),np.max(abs(out[[1,5,7]]-logits)/(1+abs(logits)))])
    assert max(err)<1e-10, (seed,err)
    return err


def run_one(seed,pair,k):
    changed=edits(pair,k)
    err=validate(pair,changed,k,seed)
    joined=np.concatenate([pair,changed.reshape(-1,3,10)])
    out=restore(seed,joined)
    return dict(seed=seed,ref=out[:,:2],late=out[:,2:].reshape(len(out),len(ROLES),2,10),err=err)


def pilot():
    dev=dict(np.load(TMP/'dev.npz'))
    pair=dev['endstate'][:384,[0,2]]
    ids=np.flatnonzero((dev['side'][:384,None,None]*pair[:,:,0,:2]>0).all((1,2)))[:4]
    build()
    def one(i):
        return run_one(dev['seed'][i],pair[i],dev['k'][i])
    tick=time.process_time()
    with ThreadPoolExecutor(2) as pool:
        z=stack(list(pool.map(one,ids)))
    print('gauge development timing',len(ids),'CPU/case',(time.process_time()-tick)/len(ids),
          'max dom preactivation, logit relative errors',z['err'].max(0),flush=True)
    i=ids[0]
    original=exchange(pair[i],dev['k'][i])
    baseline=restore(dev['seed'][i],np.concatenate([original,pair[i]]))
    np.testing.assert_array_equal(baseline[:,:2],z['late'][0,:,2])
    np.testing.assert_array_equal(baseline[:,-2:],z['ref'][0])
    print('reordered replay exact including AC controls')


def collect(limit):
    z=cohort(load('prefix'),'main')
    main=load('main')
    ids,k=alignment(z,main)
    print('aligned eligible',len(ids),'limit',limit,flush=True)
    ids=ids[:limit]
    build()
    def one(i):
        result=run_one(z['seed'][i],main['warm'][i,[N,S]],k[i])
        np.testing.assert_array_equal(result['ref'],main['late'][i][:,[N,S]])
        np.testing.assert_array_equal(result['late'][:,2],main['late'][i][:,len(NAMES):len(NAMES)+2])
        return result
    with ThreadPoolExecutor(2) as pool:
        for i in range(0,len(ids),8):
            path=TMP/f'gauge-{i:04}.npz'
            if not path.exists():
                tick=time.process_time()
                save(path,stack(list(pool.map(one,ids[i:i+8]))),tick)
    data=merge(sorted(TMP.glob('gauge-[0-9]*.npz')))
    np.testing.assert_array_equal(data['seed'],z['seed'][ids])
    np.savez_compressed(HERE/'gauge.npz',**data)
    print('gauge',len(ids),'max errors',data['err'].max(0),digest(*data.values()))


def first_step(seed,base,edited):
    state=np.concatenate([base[::-1],edited.reshape(-1,3,10)])
    before=state[:,0].copy()
    release=np.zeros((len(state),2),np.int32)
    x=rng(seed,4).standard_normal((2,B))
    after=np.empty_like(before)
    tiny._kernel()(END,1,len(state),x,state,after,release)
    motion=np.linalg.norm(after-before,axis=1).reshape(-1,2)
    return motion[1:]/motion[0]


def report_gauge():
    z=cohort(load('prefix'),'main')
    main=load('main')
    v=load('gauge')
    ix,k=alignment(z,main)
    n=len(v['seed'])
    print('Eligible at 16384 both branches aligned with p',len(ix),'examined',n,'hash',digest(*v.values()))
    ix=ix[:n]
    np.testing.assert_array_equal(v['seed'],z['seed'][ix])
    np.testing.assert_array_equal(v['ref'],main['late'][ix][:,:,[N,S]])
    np.testing.assert_array_equal(v['late'][:,:,2],main['late'][ix][:,:,len(NAMES):len(NAMES)+2])
    w=main['warm'][ix][:,[N,S]]
    state=np.stack([edits(pair,k[i]) for pair,i in zip(w,ix)])
    ratio=w[np.arange(n),1,0,1-k[ix]]/w[np.arange(n),0,0,1-k[ix]]
    direction=np.sign(ratio-1)
    prior=sides(w[:,:,0])
    print('cut both closed, S larger A, ratios below 1/4 or above 4, quantiles',
          (prior!=0).all(1).sum(),(ratio>1).sum(),((ratio<.25)|(ratio>4)).sum(),
          np.quantile(ratio,[0,.05,.25,.5,.75,.95,1]))
    print('max relative logit and gate errors',v['err'].max(0)[::-1])
    steps=np.stack([first_step(seed,base,edited) for seed,base,edited in zip(v['seed'],w,state)])
    act=v['late'][:,-1]
    base=v['ref'][:,-1,::-1]
    for a in (act,base):
        y=sides(a)
        check=np.array([geometry(row)[1][0] for row in a.reshape(-1,10)]).reshape(y.shape)
        np.testing.assert_array_equal(y,check)
    before=(sides(base)==0).astype(float)
    after=(sides(act)==0).astype(float)
    delta=after-before[:,None]
    expected=direction[:,None]*(delta[:,:,0]-delta[:,:,1])/2
    gain=dict(zip(ROLES,expected.T))
    print('rational checked',after.size+before.size,'baseline S,N open',before.sum(0))
    for i,role in enumerate(ROLES):
        norms=np.linalg.norm(state[:,i,:,0]-w[:,::-1,0],axis=-1)
        print(role,'open S,N',after[:,i].sum(0),'raw effects S,N',delta[:,i].mean(0),
              'weight edit norm p50,95',np.quantile(norms,[.5,.95]),
              'first step ratio p5,50,95',np.quantile(steps[:,i],[.05,.5,.95]))
        estimate('D_'+role,gain[role])
        for name,mask in [('S larger',ratio>1),('N larger',ratio<1)]:
            if mask.sum()>=8:
                estimate('  '+name,gain[role]*mask,mask)
    for a,b in [('A','C'),('AC','G'),('clipAC','clipG'),('AC','O'),('AC','J'),('O','G'),('J','G')]:
        estimate('D_'+a+'−D_'+b,gain[a]-gain[b])
    print('abs O−G, J−G',abs((gain['O']-gain['G']).mean()),abs((gain['J']-gain['G']).mean()))
    for t,weights_t in zip(AFTER,v['late'].transpose(1,0,2,3,4)):
        print(t,'S,N open counts by role',*map(tuple,(sides(weights_t)==0).sum(0).tolist()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','collect','report'])
    parser.add_argument('limit',nargs='?',type=int,default=384)
    args=parser.parse_args()
    if args.stage=='pilot':
        pilot()
    elif args.stage=='collect':
        collect(args.limit)
    else:
        report_gauge()
