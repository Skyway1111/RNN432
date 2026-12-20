"""Pre-batch forecasts, actual AdamW forks and hard endpoint measurements."""
import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic,process_time
from threading import Lock
import torch
from az import zoo
from design import *
from score import scores,KEYS,PAIR

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
mutex=Lock()
# All treatments at release. The first five also continue with the same future batches.
TAPS=(0,1,2,4,8,16,32,64)
LIVE=5
CONFIG={'main':(32768,0,4096,8192), 'repeat':(32768,7,4096,8192), 'earlier':(16384,0,4096,8192)}

def prepare(i,state,t):
    with mutex:
        net,opt,schedule=zoo.training(zoo.initialize(FIRST+i if i<7000 else 5498000).double())
    j=0
    for p in net.parameters():
        w,m,v=torch.from_numpy(state[:,j:j+p.numel()].copy()).reshape(3,*p.shape)
        p.data.copy_(w)
        opt.state[p]=dict(step=torch.tensor(float(t)),exp_avg=m,exp_avg_sq=v)
        j+=p.numel()
    assert j==432
    schedule.last_epoch=t
    opt.param_groups[0]['lr']=schedule.base_lrs[0]*schedule.lr_lambdas[0](t)
    return net,opt,schedule

def follow(i,s,t,b,y,stops):
    training=prepare(i,s,t)
    net,opt,_=training
    out=[]
    for step in range(1,stops[-1]+1):
        assert abs(opt.param_groups[0]['lr']-rate(t+step-1))<1.e-14
        zoo.update(training,b[step-1],y[step-1])
        if step==1:
            grad=torch.cat([p.grad.ravel() for p in net.parameters()]).numpy()
        if step in stops: out.append(zoo.flat(net))
    return np.stack(out),zoo.snapshot(training),grad

def traces(i,s,t,seq,design,offset,stops=TAPS):
    x=seq[0]
    b=torch.from_numpy(seq)
    y=b.argsort(dim=2,stable=True)[:,:,-2]
    native,after,g=follow(i,s,t,b[:1],y[:1],(1,))
    pre=s[0]
    delta=native[0]-pre
    num=gradient(pre,x,labels(x))
    checks=np.r_[max(abs(num-g)),abs(np.stack(adam(s,num,t))-after).max(axis=1)]
    assert max(checks)<1.e-9,checks
    calibration=stream(i,t,offset+6).standard_normal((2048,10))
    arms,detail=balance(pre,delta,g,design['scores'],design['sham'],x,calibration)
    detail.update(grad=g,after=after,checks=checks,allarms=arms)
    initial=np.vstack((arms[:LIVE].reshape(-1,432),native))
    path=[initial]
    if len(stops)>1:
        paths=[]
        for w in initial:
            s1=after.copy()
            s1[0]=w
            paths.append(follow(i,s1,t+1,b[1:],y[1:],stops[1:])[0])
        path.extend(np.stack(paths,axis=1))
    return np.stack(path),detail

def measure(i,s,design,config,stops=TAPS):
    t,offset,n,v=config
    seq=stream(i,t,offset+3).standard_normal((stops[-1]+1,1024,10),dtype=np.float32).astype(float)
    path,result=traces(i,s,t,seq,design,offset,stops)
    x=stream(i,t,offset+4).standard_normal((n,9))
    xval=stream(i,t,offset+5).standard_normal((v,10))
    yval=labels(xval)
    arms=result['allarms']
    endpoint=np.vstack((arms.reshape(-1,432),path[0,-1]))
    allscore,changes=scores(endpoint,x)
    validation=np.array([loss(w,xval,yval) for w in endpoint])
    outcome=[np.vstack([allscore[:2*LIVE],allscore[-1]])]
    switches=[changes[:LIVE]]
    yoke=[]; ytimes=[]
    for h,z in zip(stops[1:],path[1:]):
        a,b=scores(z,x)
        outcome.append(a); switches.append(b)
        if h in (8,32):
            # Add exactly the native displacement to both ends, no differential gradients.
            control=path[0,:2]+(z[-1]-path[0,-1])
            yoke.append(scores(control,x)[0])
            ytimes.append(h)
    result.update(allscore=allscore,change=changes,validation=validation,trajectory=np.stack(outcome),
                  churn=np.stack(switches),yoke=np.array(yoke),ytimes=np.array(ytimes),
                  # Weights retained for independent audits and descriptive follow-ups.
                  weights=path[:,[0,1,-1]])
    return result

def pack(rows):
    return {k:np.stack([z[k] for z in rows]) for k in rows[0]}

def source(config):
    z=load(HOME/'starts.npz')
    n=len(z['ids'])
    np.testing.assert_array_equal(z['ids'],np.arange(n)+FIRST)
    np.testing.assert_array_equal(z['ages'],AGES)
    return z['states'][:,AGES.index(config[0])].astype(float)

def experiment(kind,name,first=0,last=None,threads=2):
    config=CONFIG[name]
    s=source(config)
    n=len(s)
    if last is None: last=n
    locks=HOME/f'prior_{name}.npz'
    if kind!='prior':
        stored=load(locks)
        np.testing.assert_array_equal(stored['ids'],np.arange(n)+FIRST)
        np.testing.assert_array_equal(stored['config'],config)
    t0,c0=monotonic(),process_time()
    def one(i):
        if kind=='prior': return forecast(i,config[0],s[i],config[1])
        row={k:stored[k][i] for k in ('scores','sham')}
        return measure(i,s[i],row,config)
    parts=[]
    with ThreadPoolExecutor(threads) as pool:
        for lo in range(first,last,16):
            hi=min(lo+16,last)
            chunk=CACHE/f'{kind}_{name}_{lo}_{hi}.npz'
            if '--resume' in sys.argv and chunk.exists():
                data=load(chunk)
            else:
                data=pack(list(pool.map(one,range(lo,hi))))
                if (first,last)==(0,n): store(chunk,**data)
            parts.append(data)
            print(kind,name,lo,hi,'CPU/wall',round(process_time()-c0,2),round(monotonic()-t0,2))
    out={k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
    output=HOME/f'{kind}_{name}.npz'
    if (first,last)!=(0,n):
        if output.exists():
            old=load(output)
            for k,v in out.items(): np.testing.assert_array_equal(old[k][first:last],v,err_msg=k)
            print('exact replay',output.name,first,last,len(out),'keys')
        else:
            store(CACHE/f'{kind}_{name}_{first}_{last}.npz',**out)
        return
    meta={} if kind=='prior' else dict(names=NAMES,live=LIVE,taps=TAPS,keys=KEYS,pairs=PAIR)
    store(output,ids=FIRST+np.arange(n),config=np.array(config),**meta,**out)

if __name__=='__main__':
    experiment(*sys.argv[1:3],*[int(a) for a in sys.argv[3:] if a!='--resume'])
