"""Stock PyTorch cross-check of the independent gradient forecast and the last exact-loss forks."""
from verify import direct,choose
from report import data
from study import *
from live import train
import sys
import torch as t

def check_early(count):
    g=7; d,n=sz(g)
    err=np.zeros(6)
    for kind in ('live','repeat'):
        z=dict(np.load(HOME/f'project7{kind}.npz'))
        for i in range(len(z['ids'])):
            w=raw(g)[0][i,0].astype(float)
            sample=3 if kind=='live' else 5
            step,g0,_=train(g,i,sample)
            arms=z['step'][i]
            u=arms-step[0]
            err[0]=max(err[0],np.ptp(norm(u)),np.max(abs(norm(arms)-norm(step[0]))))
            err[1]=max(err[1],max(abs(u@g0)))
            x=t.tensor(inputs(g,i,sample,1)[0],dtype=t.double)
            y=x.argsort(dim=1,stable=True)[:,-2]
            actual=[]
            for dz in arms:
                a,r,o=map(t.tensor,unpack(w+dz,d))
                h=t.zeros((len(x),d),dtype=t.double)
                for token in x.T: h=t.relu(t.nn.functional.linear(h,r)+token[:,None]*a)
                loss=t.nn.functional.cross_entropy(t.nn.functional.linear(h,o),y)
                actual.append(loss.item())
            err[2]=max(err[2],max(abs(np.array(actual[::2])-actual[1::2])))
            if i not in np.linspace(0,55,count,dtype=int): continue
            panel=key(g,i,4) if kind=='live' else 5209000+i
            x=rng(panel).standard_normal((4096,n-1))
            native=choose(*direct(w,x,d),x)
            for j,dz in enumerate(arms):
                m=direct(w+dz,x,d)
                ga=choose(*m,x)-native
                b=choose(*m,x,pair=True)[0]
                ref=z['ests'][i,j//2,j%2,:3]
                err[3:]=np.maximum(err[3:],abs(ref-np.r_[ga,b]))
    print('Last 56, two batches. Max deviations all norm, CE slope, post CE. Independent inequality G A B on',count,'starts both',err)
    assert err.max()<1.e-9

def prior_check(count):
    # Independent BPTT via PyTorch, actual AdamW moment tensors. Archived age and learning rate.
    g=0; d,n=sz(g); t0=AGES[g]
    f=data(g,'forecast')
    largest=np.zeros(2)
    for i in np.linspace(0,127,count,dtype=int):
        state=raw(g)[0][i].astype(float)
        w,m,v=map(t.tensor,state)
        moves=[]; grads=[]
        for x in inputs(g,i,0,32):
            x=t.tensor(x,dtype=t.double)
            p=t.nn.Parameter(w.clone())
            opt=t.optim.AdamW([p],lr=.01*.01**(2*t0/2**20),weight_decay=.001)
            opt.state[p].update(step=t.tensor(float(t0)),exp_avg=m.clone(),exp_avg_sq=v.clone())
            h=t.zeros((len(x),d),dtype=t.double)
            for token in x.T:
                h=t.relu(t.nn.functional.linear(h,p[d:d*d+d].view(d,d))+t.outer(token,p[:d]))
            out=t.nn.functional.linear(h,p[-n*d:].view(n,d))
            loss=t.nn.functional.cross_entropy(out,x.argsort(dim=1,stable=True)[:,-2])
            loss.backward()
            grads.append(p.grad.clone())
            opt.step()
            moves.append(p.detach()-w)
        err=[np.max(abs(t.stack(x).mean(0).numpy()-y)) for x,y in
             ((moves,f['steps'][i,0]),(grads,f['gradient'][i]))]
        largest=np.maximum(largest,err)
    print('Stock double AdamW next displacement, mean gradient independent deviations. Starts',count,'x 32 batches',largest)
    assert largest.max()<1.e-10

if __name__=='__main__':
    a,b=map(int,sys.argv[1:3])
    prior_check(a)
    check_early(b)
