"""Alternative targets by sorting the other nine; untied FP64 autograd oracle."""
import os
import sys
from time import monotonic

import torch as th
from scipy.special import ndtr
from torch.nn.functional import cross_entropy

from az.zoo import checkpoint
from spec import *
from train import Trainer,initial,layout,gradient,resources,setup


def oracle(w,x,j,rival,arms,coins):
    x = np.asarray(x,float)
    n = len(x)
    rows = np.arange(n)
    order = x.argsort(1,kind='stable')
    y,top = order[:,-2:].T
    h = (top==8)&(y==9)
    swap = (top==9)&(y==8)
    a,r,o = [th.tensor(val,requires_grad=True) for val in unpack(w)]
    xt = th.tensor(x)
    prev = th.zeros(n,16,dtype=th.float64)
    src,pre = [],[]
    for col in xt.T:
        src.append(prev)
        pre.append(prev@r.T+col[:,None]*a)
        prev = pre[-1].relu()
    z = prev@o.T

    def grads(loss):
        inp,rec,out,*terms = th.autograd.grad(loss,[a,r,o,*pre],retain_graph=True)
        each = th.stack(terms)*th.stack(src)[:,:,j,None]
        g = th.cat([t.ravel() for t in (inp,rec,out)]).numpy()
        return g,each.detach().numpy(),terms[-1].numpy()

    ce = cross_entropy(z,th.tensor(y))
    natural,by_use,final = grads(ce)
    y1 = np.eye(10)[y]
    cache = {}
    masks = {}
    for pos in range(10):
        keep = np.delete(np.arange(10),pos)
        s,m = keep[x[:,keep].argsort(1,kind='stable')[:,-2:]].T
        l,hi = ndtr(x[rows,s]), ndtr(-x[rows,m])
        q = np.zeros_like(x)
        q[rows,m] = hi/(l+hi)
        q[rows,s] = l/(l+hi)
        q[pos==y] = y1[pos==y]
        v = y1-q
        masks[pos] = (v,m,s)
    def term(pos,mode):
        if (pos,mode) not in cache:
            v,m,s = masks[pos]
            filt = [np.zeros(n,bool),np.ones(n,bool),m==9,s==9,(m!=9)&(s!=9),(m==9)|(s==9),
                    (m==7)|(s==7),m!=9,s!=9,m==7,s==7,h,(m==9)&~h,~h][mode]
            q = th.tensor(v*filt[:,None])
            cache[pos,mode] = grads(-(z*q).sum()/n)
        return cache[pos,mode]
    gA,tA,fA = term(8,2)
    dA = tA[-1,:,j].sum()
    v,m,s = masks[8]
    dH = by_use[-1,h,j].sum()
    dswap = by_use[-1,swap,j].sum()
    veto = ((z[:,9]-z.mean(1))*th.tensor(-v[:,9]*(m==9))).sum()/n
    values = [0.,dA,term(8,3)[1][-1,:,j].sum(),term(8,1)[1][-1,:,j].sum(),
              tA[-1,h,j].sum(),tA[-1,~h,j].sum(),grads(veto)[1][-1,:,j].sum(),
              0.,0.,0.,tA[:-1,:,j].sum(),tA[-2,:,j].sum(),tA[:,:,j].sum(),
              dH,dswap,by_use[-1,h[rows^1],j].sum(),by_use[-2,h,j].sum(),
              term(8,5)[1][-1,:,j].sum(),term(8,4)[1][-1,:,j].sum()]
    ref = []
    raw = src[-1].detach().numpy()
    for arm in arms:
        pos,mask,method = SPEC[arm]
        g = natural-term(pos-1,mask)[0]
        delta = np.sign(method)*values[abs(method)]
        k = j
        if arm in ('sign','CEsign'):
            idx = int(arm=='CEsign')
            delta = coins[idx]*[dA,dH][idx]
        if arm in ('other','CEother'):
            k = rival
            delta = dA if arm=='other' else dH
        g[16+17*k]-=delta
        if abs(method)==7:
            g[272:]-=np.sign(method)*gA[272:]
        if abs(method) in (8,9):
            dg = np.sign(method)*(fA.T@raw)
            dg[j,j] = 0
            rec = g[16:272].reshape(16,16)
            if abs(method)==8:
                rec[j]-=dg[j]
            else:
                rec[:,j]-=dg[:,j]
        ref.append(g)
    return np.stack(ref),[dA,values[4],dH,dswap]


def check_cpu():
    assert not os.getenv('CUDA_VISIBLE_DEVICES')
    th.set_num_threads(2)
    rng = np.random.default_rng(DEV)
    for seed in range(5):
        w = initial(seed,1)[0,0]
        np.testing.assert_array_equal(w,np.concatenate([v.ravel() for v in checkpoint(seed,0)]))
        x = rng.normal(size=(1024,10))
        if seed==0:
            x[:6,[8,9]] = 5.
        n = th.nn.RNN(1,16,bias=False,nonlinearity='relu',batch_first=True).double()
        linear = th.nn.Linear(16,10,bias=False).double()
        params = [*n.parameters(),*linear.parameters()]
        th.nn.utils.vector_to_parameters(th.tensor(w).double(),params)
        xt = th.tensor(x)
        ce = cross_entropy(linear(n(xt[...,None])[1][0]),xt.argsort(dim=1,stable=True)[:,-2])
        g = np.concatenate([v.detach().numpy().ravel() for v in th.autograd.grad(ce,params)])
        a,extras = oracle(w,x,seed,15,ARMS,[-1,1])
        vals = dict(zip(ARMS,a))
        np.testing.assert_allclose(g,vals['N'],rtol=0,atol=1e-14)
        for left,right in [('A B D','C N N'),('A B','AB N'),('U V','N A'),
                           ('dB B+dB','B N'),('C+dA U','C N'),('dH dL','U N'),
                           ('early U','self N'),('dC C+dC','C N'),('A C+A','C N'),
                           ('AH AL','A N'),('C+H AH','C N'),('dAB dD','dC N'),('dAB AB+dA','AB dB'),
                           ('A+read read','A N'),('A+row row','A N'),('A+col col','A N'),('A+self self','A N')]:
            diff = sum(vals[k] for k in left.split())-sum(vals[k] for k in right.split())
            assert abs(diff).max()<2e-14
    rates = np.array([.01*min(1,t/16384)*max(.01,.01**(2*t/2**20)) for t in range(END)],'f')
    np.testing.assert_array_equal(rates,LR)
    print('Stock CPU initializations 5, stock FP64 autograd incl ties, gradient partitions 85, all LR exact')


def verify(tr,src,sites,t):
    tr.start(src,t,DEV+100,sites)
    tr.advance(1)
    state = tr.state()
    g = tr.w.grad.cpu().numpy().reshape(tr.n,len(tr.arms),432)
    err = []
    for b,(j,rival) in enumerate(sites[:min(tr.n,4)]):
        ref,aux = oracle(src[b,0],tr.x[b].cpu().numpy(),j,rival,tr.arms,tr.coins[b].cpu().numpy())
        diff = g[b]-ref
        err.append([abs(diff).max(),np.max(np.linalg.norm(diff,axis=1)/np.linalg.norm(ref,axis=1))])
        if tr.active:
            obs = tr.terms[b*len(tr.arms),1:].cpu().numpy()
            print('dev',t,b,'abs aux',abs(obs-aux).max())
            for ii,name in enumerate(tr.arms):
                if not SPEC[name][1] and name not in ('read','row','col'):
                    off = np.ones(432,bool)
                    k = rival if name in ('other','CEother') else j
                    off[16+k*17] = False
                    np.testing.assert_array_equal(g[b,0,off],g[b,ii,off])
            arm = dict(zip(tr.arms,g[b]))
            np.testing.assert_allclose(arm['U']+arm['V'],arm['A']+arm['N'],atol=3e-6,rtol=1e-6)
            np.testing.assert_allclose(arm['A']+arm['B'],arm['AB']+arm['N'],atol=4e-6,rtol=1e-6)
    w,m,v = src.astype(float).transpose(1,0,2)[:,:,None]
    m = .9*m+.1*g
    v = .999*v+.001*g.astype(float)**2
    update = (.001*w+m/(1-.9**(t+1))/(np.sqrt(v/(1-.999**(t+1)))+1e-8))
    truth = np.stack([w-LR[t]*update,m,v],2)
    adam = abs(truth-state).max(axis=(0,1,3))
    print('t, arms, max abs & relative vs FP64 oracle, AdamW errors',t,len(tr.arms),np.max(err,axis=0),adam)
    assert np.max(err,axis=0)[1]<.005 and adam[0]<1e-5
    return tr.x.clone(), state


def pilot():
    kernel = setup()
    src = initial(DEV,16)
    sites = np.array([[i,15-i] for i in range(16)])
    base = Trainer(kernel,16)
    verify(base,src,sites,0)
    base.advance(CUT-1)
    cut = base.state()[:,0]
    for size in (2,4,8):
        tr = Trainer(kernel,size,ARMS)
        x,state = verify(tr,cut[:size],sites[:size],CUT)
        tr.start(cut[:size],CUT,DEV+100,sites[:size])
        tr.advance(1)
        np.testing.assert_array_equal(tr.state(),state)
        assert th.equal(tr.x,x)
        tr.advance(255)
        solo = Trainer(kernel,size)
        solo.start(cut[:size],CUT,DEV+100)
        solo.advance(256)
        np.testing.assert_array_equal(tr.state()[:,0],solo.state()[:,0])
        assert th.equal(tr.x,solo.x)
        print('restart, solo replay and unselected coordinates exact',size)
        t0 = monotonic()
        out = tr.run([CUT+512,CUT+1280])
        elapsed = monotonic()-t0
        print('active n,variants,us per model-update',size,len(ARMS),elapsed*1e6/tr.b/1024)
    tr = Trainer(kernel,64)
    tr.start(initial(DEV,64),0,DEV+80)
    tr.advance(32)
    th.cuda.synchronize()
    t0 = monotonic()
    tr.run([1056])
    print('unedited n64 us per model-update',(monotonic()-t0)*1e6/64/1024)
    resources()


if __name__=='__main__':
    {'cpu':check_cpu,'pilot':pilot}[sys.argv[1]]()
