from native_predict import *
from torch.nn.functional import cross_entropy
arms=('N','D','V','Z','R','C','B','A')
def logits(model,x):
    return model[1](model[0](x[...,None])[1][0])
def match_model(s,size,i):
    file=dict(np.load(datafile(s,size)))
    return file['states'][i],file['rng'][i]
def train(job,index,allarms=arms,repeat=False,pilot=False,stop=256):
    s,size,model=job
    age=ages[index]
    base,counter=match_model(s,size,index)
    template=get_state(model,base,age)
    rng=torch.Generator().set_state(torch.from_numpy(counter))
    if repeat:rng.manual_seed(s+2000000+index*25000)
    states={k:deepcopy(template) for k in allarms}
    mem=[template[1].state[p]['exp_avg'] for p in template[0].parameters()]
    for k,(net,opt,sch) in states.items():
        for p in net.parameters():
            if k in ('Z','C'):opt.state[p]['exp_avg'].zero_()
            if k in ('R','B'):opt.state[p]['exp_avg'].neg_()
    if pilot:check=deepcopy(template)
    out=[]
    for i in range(1,stop+1):
        x=torch.randn(1024,size[1],generator=rng)
        y=x.sort(dim=1,stable=True).indices[:,-2]
        if not repeat:
            with torch.no_grad():p=logits(template[0],x).softmax(1)
        for k,state in states.items():
            if k in ('N','Z','R'):
                update(state,x,y)
                if k=='N' and pilot:
                    net,opt,sch=check
                    opt.zero_grad(set_to_none=True)
                    z=logits(net,x)
                    g=torch.autograd.grad(cross_entropy(z,y),tuple(net.parameters()))
                    for a,b in zip(net.parameters(),g):a.grad=b
                    opt.step();sch.step()
                    np.testing.assert_array_equal(get_optimizer(check),get_optimizer(state))
                continue
            net,opt,sch=state
            opt.zero_grad(set_to_none=True)
            if k=='V':
                for a in net.parameters():a.grad=torch.zeros_like(a)
            else:
                z=logits(net,x)
                delta=(z.detach().softmax(1)-p)/len(x)
                if pilot and i==1:
                    assert torch.count_nonzero(delta)==0
                if pilot and k=='D' and i in (1,4,64):
                    target=-torch.sum(torch.log_softmax(z,1)*p)/len(x)
                    ref=torch.autograd.grad(target,tuple(net.parameters()),retain_graph=True)
                z.backward(delta)
                if pilot and k=='D' and i in (1,4,64):
                    for a,b in zip(net.parameters(),ref):torch.testing.assert_close(a.grad,b,atol=2e-5,rtol=1e-3)
                if k=='A':
                    for a,b in zip(net.parameters(),mem):a.grad.add_(b)
            opt.step();sch.step()
        if i in horizons:
            out.append(np.stack([flat(states[k][0])-base[0] for k in allarms]))
            if pilot and not repeat and i==1:
                np.testing.assert_array_equal(out[-1][allarms.index('V')],out[-1][allarms.index('D')])
    return np.stack(out)
def pilot():
    tic=process_time()
    for s in [0,1]:
        for size in sizes:
            d,n=size
            model=initialize(s,size)
            for j in ([1,3,5] if s==0 else [3]):
                a=train((s,size,model),j,pilot=True,stop=64)
                w=match_model(s,size,j)[0]
                g=natural_gradient(field.unpack(w[0],*size),np.random.default_rng(864854+n).normal(size=(32768,n)))
                forecast,stability=projection(w,size,ages[j],g,np.load(datafile(s,size,'pilotg'))['grams'][j],s)
                r=slice(d,d+d*d)
                def agree(x,y):
                    return (.5+.5*np.sign(x[...,r])*np.sign(y[...,r])).mean(-1)
                t=a[-1];f=forecast[3]
                N,D,V,Z,R,C,B,A=t
                print(s,size,ages[j],round(process_time()-tic,3),'finite',np.isfinite(a).all(),flush=True)
                print('signs N',''.join(arms),agree(t,N).round(4),'forecast',agree(f[:8],N).round(4))
                print('norm',np.round(np.linalg.norm(t,axis=1)/np.linalg.norm(N),4),'distill effect',round(agree(D-C,N-Z),4),'raw',round(agree(V,N-Z),4),'H',round(agree(f[3],N-Z),4),'D fit',round(agree(f[2],D),4))
if __name__=='__main__':pilot()
