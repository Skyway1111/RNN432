"""Independent PyTorch recurrence, optimizer, gradient and dose from identical cuts."""
from concurrent.futures import ThreadPoolExecutor
import sys
from time import process_time
import numpy as np
import torch
import torch.nn.functional as F
from az.zoo import initialize,snapshot
from model import HERE,AGE,RNG,lock
from trial import collect,digest

ARMS='NUHLP'
ADD=('Uv','NR')


def restore(i,state,age):
    with lock:
        net=initialize(i)
    opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.001)
    start=0
    for p in net.parameters():
        w,m,v=torch.from_numpy(state[:,start:start+p.numel()].copy()).reshape(3,*p.shape)
        p.data.copy_(w)
        opt.state[p]=dict(step=torch.tensor(float(age)),exp_avg=m,exp_avg_sq=v)
        start+=p.numel()
    np.testing.assert_array_equal(snapshot((net,opt,None)).astype('f'),state)
    return net,opt


def values(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach()


def stock(i,s,j,seeds,stop=3072):
    idx=torch.zeros(432,dtype=torch.bool)
    idx[16+16*j:32+16*j]=True
    nets={a:restore(seeds[0],s,AGE) for a in ARMS}
    trace={}
    checks=[]
    for base,n,stream in [(0,1024,seeds[1]),(1024,2048,seeds[2])]:
        if base>=stop:
            break
        if base:
            nt,ut=(snapshot((*nets[a],None)).astype('f') for a in 'NU')
            uv=ut.copy()
            uv[2]=nt[2]
            nr=nt.copy()
            nr[0,16:272]=ut[0,16:272]
            for k,y in zip(ADD,[uv,nr]):
                nets[k]=restore(seeds[0],y,AGE+1024)
        rng=RNG([stream,AGE])
        for t in range(base,min(base+n,stop)):
            x=torch.from_numpy(rng.standard_normal((10,1024),dtype=np.float32).T.copy())
            label=x.argsort(dim=1,stable=True)[:,-2]
            if not base:
                ranks=x[:,:9].sort(dim=1,stable=True)
                S,M=ranks.values[:,-2:].double().T
                top=ranks.indices[:,-1]
                # CE correction through one detached prefix and one live final row.
                residual=(x[:,9]>=M).double()-torch.special.ndtr(-M)/torch.special.ndtr(-S)
                residual*=x[:,9]>=S
            for arm,(net,opt) in nets.items():
                rate=.01*min((AGE+t)/16384,1)*max(.01,.01**(2*(AGE+t)/1048576))
                opt.param_groups[0]['lr']=rate
                opt.zero_grad(set_to_none=True)
                h,z=net[0](x.unsqueeze(-1))
                loss=F.cross_entropy(net[1](z[0]),label)
                loss.backward()
                if not base and arm in 'UHP':
                    with torch.no_grad():
                        r=net[0].weight_hh_l0
                        last=h[:,8]
                        col=net[1].weight[:,j]
                        active=(h[:,9,j]>0).float()
                        if arm=='U':
                            g=last.T@(active*residual.float()*(col[top]-col[9]))/len(x)
                            signed=torch.copysign(g.norm(),g.sum())
                        elif arm=='H':
                            axis=last.T@active
                            if axis.norm()==0:
                                axis[j]=1
                            g=axis*(signed/axis.norm())
                        else:
                            a=net[0].weight_ih_l0[j,0]
                            if a==0:
                                g=torch.zeros_like(r[j])
                            else:
                                p=torch.special.ndtr(last.double()@r[j].double()/a.double())
                                g=last.T@(.5*p*(1-p)**9).float()/len(x)
                                g*=torch.sign(a)*(col[:9].mean()-col[9])
                        r.grad[j]+=g
                match=not base and arm in 'UHL'
                if match:
                    old=values(net).double()
                opt.step()
                if match:
                    step=values(net).double()-old
                    blocks=(idx,~idx)
                    if arm=='U':
                        pair=[step[m].norm() for m in blocks]
                    else:
                        with torch.no_grad():
                            for m,rms in zip(blocks,pair):
                                step[m]*=rms/step[m].norm()
                            torch.nn.utils.vector_to_parameters((old+step).float(),net.parameters())
                            d=values(net).double()-old
                            checks.append([abs(float(d[m].norm()/q)-1) for m,q in zip(blocks,pair)])
                if t+1 in (1,64,1024,1280,2048,3072):
                    trace[f'{arm}:{t+1}']=values(net).numpy()
    return dict(names=np.array(list(trace)),w=np.stack(list(trace.values())),worst=np.max(checks,0))


def run(i,source,pilot=False,stop=3072):
    s,j=source['before'][i,0],int(source['j'][i])
    seeds=(2440022+i,2440322+i,2440422+i) if pilot else (2442000+i,2446000+i,2448000+i)
    result=stock(i,s,j,seeds,stop)
    raw=source['w'][i]
    for k in ['N','U','H','L','P']:
        for t in [64,1024,3072]:
            if t>stop: break
            idx=list(source['names']).index(f'{k}:{t-1024}')
            other=list(result['names']).index(f'{k}:{t}')
            assert np.isfinite(result['w'][other]).all()
            if pilot:
                print('stock max |dW| vs main',k,t,abs(raw[idx]-result['w'][other]).max())
    assert result['worst'].max()<.002
    return result


def acquire(n,check=False):
    tic=process_time()
    with np.load(HERE/'raw8192.npz') as f:
        d=dict(f)
    models=[]
    with ThreadPoolExecutor(2) as pool:
        for i,y in enumerate(pool.map(lambda k:run(k,d),range(n))):
            models.append(y)
            print('Torch',i+1,round(process_time()-tic,2),flush=True)
    data=collect(models)
    if check:
        with np.load(HERE/'stock.npz') as f:
            assert digest(data)==digest(dict(f))
    else:
        np.savez(HERE/'stock.npz',**data)
    print('stock',digest(data))


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='pilot':
        with np.load(HERE/'.cache/8192_22_24.npz') as f:
            a=run(0,dict(f),True,int(sys.argv[2]))
            print(a['worst'])
    else:
        acquire(int(sys.argv[1]),'check' in sys.argv)
