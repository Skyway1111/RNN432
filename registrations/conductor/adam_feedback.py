"""Separate feedback through probabilities from changes to the derivative of logits."""
from adam_response import *
from torch.nn.functional import cross_entropy
from collections import namedtuple
rootfb=dir0.parent/'probability'
rootfb.mkdir(exist_ok=True)
cohort=range(864000,864064)
stops=(1,2,4,8,16,32,64)
dose=(1.,.125)
schemes=('X','P','J','D','H','I','S','K','M','L','E','B')
def train_prefix(s,model):
    return prefix((s,model))
def transfer_fb(l):
    m=np.zeros_like(l);z=m.copy()
    out=[]
    for t in range(4096,4160):
        rate=.01*(t/16384*.01**(2*t/2**20))
        m=.9*m+.1*(1-l*z)
        z=(1-.001*rate)*z+rate*m
        if t+1-4096 in stops:out.append(z.copy())
    return np.stack(out)
def ablations(s,w,grams):
    H,K=grams
    P=1/(np.sqrt(w[2]/(1-.999**4096))+1e-8)
    S=np.random.default_rng(3270000+s).choice([-1.,1.],432)
    static=np.stack([H,np.diag(np.diag(H)),H*S*S[:,None],K*(P@np.diag(H))/(P@np.diag(K))])
    return static
def zvalue(state,x):
    net=state[0]
    return net[1](net[0](x[...,None])[1][0])
def pull(z,net,adjoint,keep=False):
    return torch.autograd.grad(z,tuple(net.parameters()),grad_outputs=adjoint,retain_graph=keep)
def place(state,g):
    net,opt,schedule=state
    for param,v in zip(net.parameters(),g):param.grad=v
    opt.step();schedule.step()
def asvector(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach()
def add(g,x):
    off=0
    out=[]
    for z in g:
        out.append(z+x[off:off+z.numel()].view_as(z))
        off+=z.numel()
    return out
def clip_norm(state,start,reference,native):
    candidate=asvector(state[0])-start
    dx=candidate-native
    size=torch.linalg.vector_norm(reference-native)
    norm=torch.linalg.vector_norm(dx)
    if norm>0:
        target=asvector(state[0])+dx*(size/norm-1.)
        with torch.no_grad():
            off=0
            for a in state[0].parameters():
                a.copy_(target[off:off+a.numel()].view_as(a))
                off+=a.numel()
def adjoint(logits,label,d):
    with torch.enable_grad():
        z=logits.detach().requires_grad_(True)
        loss=cross_entropy(z,label['Z']) if d>0 else cross_entropy(z,label['N'])
        if 0<d<1:loss=d*loss+(1-d)*cross_entropy(z,label['N'])
        return torch.autograd.grad(loss,z)[0]
def paired(s,net,grams,check=False,repeat=False):
    state,rng=load_prefix(s,net)
    if repeat:rng.manual_seed(s+2000000)
    params=payload(s)['state']
    static=torch.as_tensor(ablations(s,params,grams)).float()
    arms=['X'] if repeat else list(schemes)
    trials={(d,k):deepcopy(state) for d in dose for k in arms}
    if check:ref,alt=deepcopy(state),deepcopy(state)
    saved=[]
    for t in range(1,1+stops[-1]):
        x=torch.randn(1024,10,generator=rng)
        label=teachers.batch(x)
        z=zvalue(state,x)
        original=asvector(state[0])
        native=pull(z,state[0],adjoint(z,label,0),True)
        if check:
            update(ref,x,label['N']);update(alt,x,label['Z'])
        adjust=[]
        for d in dose:
            diff=adjoint(z,label,d)
            base=pull(z,state[0],diff,True)
            for k in arms:
                trial=trials[d,k]
                q=trial[0]
                if k in 'HISK':
                    i='HISK'.index(k)
                    g=add(base,static[i]@(asvector(q)-original))
                elif k in 'DM':g=base
                elif k=='P':
                    with torch.no_grad():a=zvalue(trial,x)
                    g=pull(z,state[0],adjoint(a,label,d),True)
                else:
                    a=zvalue(trial,x)
                    active=k=='X' or (k=='L' and t>8) or (k=='E' and t<=8)
                    g=pull(a,q,adjoint(a,label,d) if active else diff)
                if k in 'MB':before=asvector(q)
                if k=='X':old=asvector(q)
                place(trial,g)
                if k=='X':change=asvector(q)-old
                if k in 'MB':adjust.append((trial,before,change))
        place(state,native)
        nat_step=asvector(state[0])-original
        for subject,before,change in adjust:
            clip_norm(subject,before,change,nat_step)
            if check:
                applied=asvector(subject[0])-before-nat_step
                torch.testing.assert_close(torch.linalg.vector_norm(applied),torch.linalg.vector_norm(change-nat_step),rtol=2e-4,atol=1e-6)
        if check and t==1:
            for (d,k),trial in trials.items():
                np.testing.assert_array_equal(asvector(trial[0]).numpy(),asvector(trials[d,'X'][0]).numpy())
        if check:
            for a,b in [(state,ref),(trials[1.,'X'],alt)]:
                np.testing.assert_array_equal(get_optimizer(a),get_optimizer(b))
        if t in stops:
            y=np.stack([[flat(trials[d,k][0]) for k in arms] for d in dose])
            saved.append(y-flat(state[0]))
    return np.stack(saved,1)
def pilot_fb():
    tic=process_time()
    for s in (863000,863001):
        gram0=np.load(dir0/f'gram{s}.npy')
        out=paired(s,initialize(s),gram0,True)
        a=np.load(dir0/f'actual{s}.npz')['actual'][0]
        np.testing.assert_array_equal(out[0,[0,2,4,6],0],disp(a)[:,1])
        g=disp(np.load(dir0/f'freeze{s}.npz')['fixed'][:,0]).mean(0)[1]
        print(s,'cpu',process_time()-tic,'max abs',np.nanmax(abs(out)),'finite',np.isfinite(out).all())
        print('arms',schemes)
        for j,d in enumerate(dose):
            for t in [4,8,16,64]:
                a=out[j,stops.index(t)]
                b=a[0]
                f=slice(16,272)
                r=np.linalg.norm(a,axis=1)/np.linalg.norm(b)
                print(d,t,'norm',r.round(2),'match full',cos_sign(a[:,f],b[f]).round(3),'reversed relative to initial',(1-cos_sign(a[:,f],-g[f])).round(3))
if __name__=='__main__':pilot_fb()
