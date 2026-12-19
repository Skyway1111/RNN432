from flow_closed import *
from closure import propagate,deterministic
from lag import panel,impulses,masks,oview
from itertools import combinations
from functools import cache
from scipy.special import expit
from concurrent.futures import ThreadPoolExecutor
import torch.nn.functional as F

folder=root/'rhythm'
folder.mkdir(exist_ok=True)
d,n=16,10
freqs=np.arange(1,n//2+1)
def partition(k,phase=0):
    z=np.cos(k*2*np.pi*np.arange(n)/n+phase)
    b=np.ones(n)
    b[z.argsort(kind='stable')[:5]]=-1
    return b
def teacher(b,rho):
    return (1-rho)*np.eye(n)+rho*(np.outer(b,b)+1)/n
def projector(b):return np.outer(b,b)/n
def power(x):
    x=x-x.mean(0,keepdims=True)
    z=np.abs(np.fft.rfft(x,axis=0)[1:])**2*(2/n)
    z[-1]*=.5
    return z
def basis_codes():
    codes=np.full((126,10),-1.)
    codes[:,0]=1
    for i,key in enumerate(combinations(range(1,10),4)):codes[i,key[0]]=1;codes[i,list(key)]=1
    return codes
def simulate_codes(seeds,codes,rho,stops,block=16,**kw):
    theta=np.stack([zoo.flat(zoo.initialize(s)) for s in seeds])
    inp=np.repeat(theta,len(codes),axis=0)
    tr=np.tile(np.stack([teacher(b,rho) for b in codes]),(len(theta),1,1))
    v=simulate(inp,(16,10),stops,block,teacher=t.from_numpy(tr),order=2,noise=1,**kw)
    return v.reshape(len(theta),len(codes),len(stops),432)
def describe(theta,code,x,actual=False):
    w=field.unpack(theta,16,10)
    g=propagate(w,'first',True)
    S=g[-1][1]
    probs=np.stack([q[-1] for q in g])
    pred=deterministic(w,probs[:,None])
    if actual:
        D,h=masks(w,x)
        A=impulses(w,D,n)
        centered=h-h.mean(0,keepdims=True)
        S=centered.T@centered/len(h)
        probs=D.mean(1)
        y=x.argsort(1)[:,-2]
        z0=h@w.Wo.T
        score=z0@code
        hit=np.mean(np.sign(score)==code[y])
        total=(z0.argmax(1)==y).mean()
    else:
        A=pred
        hit=total=np.nan
    ev=np.linalg.eigvals(w.Wh*probs[-min(n,4):].mean(0)[:,None])
    r=abs(ev)
    ph=np.abs(np.angle(ev))*n/(2*np.pi)
    radius=np.array([max([0,*r[abs(ph-k)<.5]]) for k in freqs])
    # Gauge-normalize. Measure recoverability in the entire hidden state and average individual signal power.
    sd=np.maximum(1e-18,np.sqrt(np.maximum(np.diag(S),0)))
    C=A/sd
    V=S/sd[:,None]/sd[None,:]
    lin=C@np.linalg.pinv(V,rcond=1e-8)@C.T
    by=C@C.T/d
    out=oview(w,A)
    stats=[hit,total,np.trace(by@projector(code)),np.trace(lin@projector(code)),
           np.trace(out@projector(code)),np.sqrt(np.mean(np.square(out))),np.linalg.norm(A-pred)/np.linalg.norm(A)]
    # Power per frequency of the dominant impulse patterns in the hidden response.
    p=power(C).mean(1)
    codes=power(code)
    dec=lambda q:np.array([np.real(np.fft.fft(np.fft.ifft(q,axis=0),axis=1)[k,k]) for k in freqs])
    return np.concatenate([stats,p,p/p.sum(),dec(lin),dec(out),radius,codes])
def summarize(theta,codes,true=False,k=12):
    x=panel(n,k,866450)
    batch=np.stack([describe(p,c,x,true) for net in theta for c,arm in zip(codes,net) for p in arm])
    return batch.reshape((*theta.shape[:-1],-1))
def brief(p,keys):
    for i,a in enumerate(keys):
        print('code',a)
        for j,v in enumerate(p[:,i].mean(0)):
            print(j,'acc,native,proj,decode,slope,rms,err',v[:7].round(3),'PSD',v[12:17].round(2),'decoded',v[17:22].round(2),'O',v[22:27].round(2),'R',v[27:32].round(2))
def train(job):
    s,b,T,net,stops=job
    state=zoo.training(net)
    rng=t.Generator().manual_seed(s+1000000)
    tr=t.tensor(T,dtype=t.float32)
    out=[]
    for k in range(1,stops[-1]+1):
        x=t.randn(1024,n,generator=rng)
        y=x.sort(dim=1,stable=True).indices[:,-2]
        zoo.update(state,x,tr[y])
        if k in stops:out.append(zoo.flat(net))
    return np.stack(out)
def pilot():
    seeds=range(4)
    codes=np.stack([partition(k,.127) for k in freqs])
    print('codes signs and powers',codes,power(codes.T).round(3),flush=True)
    stops=(256,512,1024,2048)
    tic=process_time()
    v=simulate_codes(seeds,codes,1.,stops)
    summary=summarize(v,codes)
    brief(summary,freqs)
    print('clock',process_time()-tic,flush=True)
    jobs=[(s,b,teacher(b,1.),zoo.initialize(s),stops) for s in seeds for b in codes]
    with ThreadPoolExecutor(2) as pool:actual=np.stack(list(pool.map(train,jobs))).reshape(v.shape)
    np.savez(folder/'pilot.npz',v=v,actual=actual,codes=codes)
    print('end-to-end',process_time()-tic,flush=True)
    brief(summarize(actual,codes,True),freqs)
if __name__=='__main__':pilot()
