"""Separate eager Torch implementation, including every direction and length control."""
import sys
import torch as t
from spec import *

t.set_num_threads(1)
t.set_num_interop_threads(1)


def flatten(parts):
    return t.cat([p.detach().reshape(-1) for p in parts])


class Learner:
    def __init__(self,s,d,name,age):
        self.name,self.age,self.d = name,age,d
        w,m,v = [unpack(z,d) for z in s]
        self.params = [t.nn.Parameter(t.tensor(p)) for p in w]
        self.optimizer = t.optim.AdamW(self.params,lr=0.,weight_decay=.001,foreach=False)
        for p,a,b in zip(self.params,m,v):
            self.optimizer.state[p].update(step=t.tensor(float(age)),exp_avg=t.tensor(a),exp_avg_sq=t.tensor(b))

    def gradient(self,x,y,params=None):
        params = self.params if params is None else params
        a,e,o,f = params
        h = t.zeros(len(x),self.d)
        split = x.shape[1]-1-(self.name=='D')
        for i,v in enumerate(x.T):
            layer = f if i==split else e
            h = t.nn.functional.relu(t.nn.functional.linear(h,layer)+t.outer(v,a))
        loss = t.nn.functional.cross_entropy(t.nn.functional.linear(h,o),y)
        ga,ge,go,gf = t.autograd.grad(loss,params)
        if self.name=='N':
            ge,gf = ge+gf,ge+gf
        elif self.name=='H':
            ge,gf = ge+.5*gf,gf+.5*ge
        elif self.name=='A':
            ge = ge+gf
        elif self.name=='B':
            gf = gf+ge
        return [ga,ge,go,gf]

    @t.no_grad()
    def step(self,grad,base_grad,base_step,base_params):
        kind = self.name
        it = self.age
        self.age += 1
        lr = .04/np.sqrt(self.d)*min(1.,it/16384)*max(.01,.01**(2*it/2**20))
        self.optimizer.param_groups[0]['lr'] = float(lr)
        def match(x,y):
            return x*(y.norm()/x.norm().clamp_min(1e-30))
        before = []
        for p,g,b in zip(self.params,grad,base_grad):
            p.grad = g if kind in ('N','U','L') else match(g,b)
            before.append(p*(1-.001*lr))
        self.optimizer.step()
        raw = [p-v for p,v in zip(self.params,before)]
        if kind not in ('N','U','G'):
            for p,v,s,b in zip(self.params,before,raw,base_step):
                p.copy_(v+match(s,b))
        if kind in ('J','E','F','V'):
            for k in (0,2):
                self.params[k].copy_(base_params[k])
            if kind=='E':
                self.params[3].copy_(base_params[3])
            if kind=='F':
                self.params[1].copy_(base_params[1])
        return raw


def eager(s,d,batches):
    nets = [Learner(s,d,arm,8192) for arm in ARMS]
    for batch in batches:
        x = t.tensor(batch)
        y = t.argsort(x,dim=-1,stable=True)[:,-2]
        grads = [net.gradient(x,y) for net in nets[:-1]]
        # Differentiate the two unshared contributions at the current ordinary state.
        grads.append(nets[-1].gradient(x,y,nets[0].params))
        steps = nets[0].step(grads[0],grads[0],None,None)
        for net,g in zip(nets[1:],grads[1:]):
            net.step(g,grads[0],steps,nets[0].params)
    return np.stack([flatten(net.params).numpy() for net in nets])


def compare(d,src,aux):
    peak = []
    for i in range(2):
        y = eager(src['cut'][i,1],d,aux['batches'][:,i])
        peak.append(abs(y-aux['check'][i]).max(-1))
    err = np.stack(peak)
    print(tag(d),'PyTorch stock eight steps max |difference| by arm',ARMS,err.max(0))
    assert err.max()<.005
    return err


if __name__=='__main__':
    ds = int(sys.argv[1])
    compare(ds,data(HERE/f'{tag(ds)}.npz'),data(HERE/f'fixed{tag(ds)}.npz'))
