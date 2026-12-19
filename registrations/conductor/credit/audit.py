"""Direct Torch check of a two-readout intervention, matched gradient controls and reunions."""
import sys
import torch as t
import numpy as np
from az import field,roles
from time import process_time
t.set_num_threads(1)
A='NFBOIMXPRSZGQW'
def initialize(data,age):
    p=t.nn.Parameter(t.tensor(data[0],dtype=t.float64))
    opt=t.optim.AdamW([p],weight_decay=.001,foreach=False)
    opt.state[p].update(step=t.tensor(float(age)),exp_avg=t.tensor(data[1]),exp_avg_sq=t.tensor(data[2]))
    return p,opt
def forward(p,x):
    h=t.zeros((len(x),16),dtype=p.dtype)
    for w in x.T:h=t.relu(w[:,None]*p[:16]+h@p[16:272].view(16,16).T)
    return h
def draw(gen):
    x=t.tensor(gen.normal(size=(1024,10)))
    return x,x.topk(2,dim=1).indices[:,-1]
def update(p,opt,age):
    opt.param_groups[0]['lr']=.01*min(1.,age/16384)*max(.01,.01**(age/524288))
    opt.step()
    opt.zero_grad()
def state(p,opt):
    return t.stack([p.detach(),opt.state[p]['exp_avg'],opt.state[p]['exp_avg_sq']]).numpy()
def pulse(f,o,arms,limit=64,root=3469000):
    seed,age=int(f['seed']),int(f['age'])
    q,u=f['q'],f['u']
    probes=np.random.default_rng(3469010).normal(size=(1024,10))
    np.testing.assert_array_equal(q,roles.candidates(field.unpack(u[0],16,10),probes)[:2])
    swapped=roles.exchange(u,q)
    j,k=q
    old=t.tensor(u[0])
    axis=t.zeros(16,dtype=t.double)
    axis[q]=t.tensor([1/u[0,j],-1/u[0,k]])
    rng=np.random.default_rng([3469002,seed,age])
    r=t.tensor(rng.normal(size=16))
    r-=axis*(axis@r)/(axis@axis)
    r*=axis.norm()/r.norm()
    signs=rng.choice((-1,1),64)
    v=old[k]*old[272:].view(10,16)[:,k]-old[j]*old[272:].view(10,16)[:,j]
    H=forward(old,t.tensor(probes))
    D=H@axis
    Z=H@old[272:].view(10,16).T
    c=(((Z+D[:,None]*v).softmax(1)-Z.softmax(1))@v)@D/max(D@D,1.e-15)
    np.testing.assert_allclose(float(c),o['coef'],rtol=1e-10,atol=1e-12)
    full=np.column_stack((u,swapped[:,272:]))
    error=0
    price={}
    for arm in arms:
        model,opt=initialize(full,age)
        gen=np.random.default_rng([root,seed,age])
        for i in range(limit):
            x,y=draw(gen)
            h=forward(model,x)
            out=model[272:].view(2,10,16)
            z=h@out.transpose(1,2)
            loss=t.nn.functional.cross_entropy(z.flatten(0,1),y.repeat(2),reduction='sum')/len(y)
            p,d=t.autograd.grad(loss,(h,out),retain_graph=True)
            a,b=t.autograd.grad(loss,z,retain_graph=True)[0].detach()
            V=out[1]-out[0]
            F=(b-a)@out[0]
            B=a@V
            I=(b-a)@V
            if i==0:
                np.testing.assert_allclose(V.detach(),(v[:,None]*axis),rtol=1e-10,atol=1e-12)
                J=((z[1]-z[0])*(b-a)).sum(1)
                assert min(J.detach()) > -1e-13
                np.testing.assert_allclose((I*h).sum(1).detach(),J.detach(),rtol=1e-9,atol=1e-14)
            ordinary=p-b@out[1]
            if arm in 'PRSQW':
                vec={'R':r,'S':axis.abs()}.get(arm,axis)
                xhat=h@vec
                if arm=='Q':xhat=xhat*c
                if arm=='W':xhat=((z[0]+xhat[:,None]*v).softmax(1)-z[0].softmax(1))@v
                extra=xhat[:,None]*vec/len(y)
            else:extra={'N':0.*F,'F':F,'B':B,'O':b@out[1]-ordinary,'I':I,'M':F+I,'X':F+B,'Z':I,'G':F+B}[arm]
            def grad(z):return t.autograd.grad(h,model,z.detach(),retain_graph=True)[0][:272]
            base=grad(ordinary)
            increment=grad(extra)
            if arm in 'OIPRSZG':
                denom=(opt.state[model]['exp_avg_sq'][:272]/(1-.999**(age+i))).sqrt()+1.e-8
                length=(increment/denom).norm()
                if arm in 'IO':price[i,arm]=length
                elif length>1.e-15:increment*=price[i,'O' if arm=='G' else 'I']/length*(signs[i] if arm=='Z' else 1.)
                else:increment.zero_()
            model.grad=t.cat([base+increment,d.flatten()])
            update(model,opt,age+i)
            if i+1 in (1,4,16,64):
                pos=(0,1,4,16,64).index(i+1)
                expected=o['cut'][pos,A.index(arm)]
                if arm=='O':expected=np.column_stack((expected,o['second'][pos]))
                actual=state(model,opt)[:,:expected.shape[-1]]
                discrepancy=abs(expected-actual).max()
                if discrepancy>1.e-8:print('deviation',seed,age,arm,i+1,discrepancy,flush=True)
                error=max(error,discrepancy)
    print('Torch pulse',seed,age,arms,limit,error,flush=True)
    return error
def follow(f,o,arm):
    s,age=map(int,[f['seed'],f['age']])
    init=o['cut'][-1,A.index('O' if arm in 'OK' else 'N')].copy()
    init[:,272:]=o['second'][-1] if arm in 'KY' else o['cut'][-1,0,:,272:]
    net,opt=initialize(init,age+64)
    gen=np.random.default_rng([3469003,s,age])
    delta=[]
    for i in range(64,1024 if age==8192 else 256):
        x,y=draw(gen)
        scores=forward(net,x)@net[272:].view(10,16).T
        t.nn.functional.cross_entropy(scores,y).backward()
        update(net,opt,age+i)
        if i+1 in (128,256,1024):
            z=o['tail']['NOKY'.index(arm)] if i+1==1024 else o['end'][int(i==255),(A+'KY').index(arm)]
            delta.append(float(abs(state(net,opt)-z).max()))
    print('Torch tail',s,age,arm,delta,flush=True)
    return max(delta)
if __name__=='__main__':
    from hold import read,choose,path,pulse as main,reunion,lock,HELD
    t0=process_time()
    if 'smoke' in sys.argv:
        s,a=865000,8192
        u=read(s,a)
        q=choose(u,np.random.default_rng(3469010).normal(size=(1024,10)))
        f=dict(seed=s,age=a,q=q,u=u)
        o=main(u,s,a,q)
        o['end']=reunion(o,(128,256))
        assert pulse(f,o,A,4)<1.e-10
    else:
        assert lock('f')==(HELD/'lock').read_text().strip()
        print(lock('o'),flush=True)
        for j,(s,a) in enumerate([(3460000,1024),(3460047,4096),(3460095,8192)]):
            f=dict(np.load(path('f',s,a)))
            o=dict(np.load(path('o',s,a)))
            pulse(f,o,A,64)
            for k in 'NOKY': follow(f,o,k)
    print('elapsed',process_time()-t0)
