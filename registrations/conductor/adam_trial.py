from adam_prefix import *
from project import project
from order_force import gradients,unpack
from az import utility
from experiments.reversal import advance
from scipy.special import softmax
from functools import lru_cache
from torch.nn.functional import cross_entropy
names=('N','Z','T','P','Y','A','Q','H4','H5','R','S','U')
narm=len(names)
def corrections(x):
    x=x.astype(np.float64,copy=False)
    hard=teachers.labels(x)
    f,d=project(x,5)
    D=np.eye(10)[hard['N']]-np.eye(10)[hard['Z']]
    N=np.eye(10)[hard['N']]
    T=3*d[:,2]
    Delta=[0*D,D,T,2*d[:,1],3*f[:,2],.8*(N-.1-f[:,0]),N-utility.target(x),
           d[:,:4].sum(1),d.sum(1),D-T,np.roll(T,1,axis=1),1.5*f[:,1]]
    return np.stack(Delta,1),N

def payload(seed):
    return dict(np.load(dir0/f'prefix{seed}.npz'))
def load_prefix(seed,model):
    data=payload(seed)
    state=get_state(model,data['state'])
    rng=torch.Generator().set_state(torch.from_numpy(data['rng']))
    return state,rng
def hypothetical(g,m,v,stop):
    # Same gradients at every step.
    moves=[]
    pos=np.zeros_like(g)
    for i in range(4097,4097+stop):
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        lr=.01*((i-1)/16384*.01**(2*(i-1)/2**20))
        step=-lr*m/(1-.9**i)/(np.sqrt(v/(1-.999**i))+1e-8)
        pos=pos*(1-.001*lr)+step
        if i-4096 in times:moves.append(pos.copy())
    return np.stack(moves)
def grid(seed,n):
    x=np.random.default_rng(seed).normal(size=(n,10))
    y,f=zip(*(corrections(q) for q in np.array_split(x,max(1,len(x)//8192))))
    return x,np.concatenate(y),np.concatenate(f)
def forecast(weights,panel):
    w=field.unpack(weights[0],16,10)
    x,y,N=panel
    h=advance(w,np.zeros((len(x),16)),x)
    z=h @ w.Wo.T
    p=softmax(z,1)
    g=unpack(*gradients(w,x,np.concatenate([(p-N)[:,None],y[:,1:]],axis=1)))
    g[1:]+=g[0]
    delta=hypothetical(g,weights[1],weights[2],times[-1])
    return np.concatenate([g[None],delta])
def trial(job,stop=64,pilot=False,repeat=False):
    s,net=job
    root,rng=load_prefix(s,net)
    if repeat:rng.manual_seed(s+2000000)
    states=[deepcopy(root) for k in names]
    if pilot:
        refs=[deepcopy(root) for _ in range(2)]
    out=[]
    for i in range(1,stop+1):
        x=torch.randn(1024,10,generator=rng)
        label=teachers.batch(x)
        corr,N=corrections(x.numpy())
        # Work in FP64 for the analytic projection then pass the corrected derivative to the FP32 model.
        corr[:,9]-=corr[:,1]
        if pilot:
            np.testing.assert_array_equal(N.argmax(1),label['N'])
            np.testing.assert_array_equal((N-corr[:,1]).argmax(1),label['Z'])
            assert abs(corr.sum(2)).max()<1e-9
        c=torch.from_numpy(corr).float()
        if pilot:
            for j,k in enumerate(('N','Z')):update(refs[j],x,label[k])
        for j,(model,opt,sched) in enumerate(states):
            opt.zero_grad(set_to_none=True)
            z=model[1](model[0](x[...,None])[1][0])
            loss=cross_entropy(z,label['Z' if j in (1,9) else 'N'])
            if j>1:loss=loss+(c[:,j]*z).sum()/len(x)
            loss.backward()
            opt.step();sched.step()
            if j<2 and pilot:
                np.testing.assert_array_equal(get_optimizer(refs[j]),get_optimizer(states[j]))
        if i in times:
            out.append(np.stack([flat(m) for m,_,_ in states]))
    out=np.stack(out)
    assert np.isfinite(out).all()
    return out
def pilot():
    tic=process_time()
    g=grid(863501,32768)
    print('pilot forecast grid built',process_time()-tic)
    for i in range(2):
        points=payload(i)['state']
        pred=forecast(points,g)
        print('predicted',i,process_time()-tic)
        amp=trial((i,initialize(i)),64,True)
        print('trained',i,process_time()-tic)
        def relative(z,t):
            y=t[1]-t[0]
            shift=z-z[:1]
            cos=(shift[1:] @ y)/np.linalg.norm(y)/np.linalg.norm(shift[1:],axis=1)
            err=(np.sum((shift[1:]-y)**2,1)/(y @ y))
            return np.round(cos,3),np.round(err,3)
        print(names[1:])
        print('g',relative(pred[0],pred[0]))
        print('mean arm at one',relative(pred[1],pred[1]))
        for j,t in enumerate(times):
            print(t,'actual',relative(amp[j],amp[j]))
            print(t,'pred',relative(pred[j+1],amp[j]))
        print('max',abs(amp).max())
if __name__=='__main__':pilot()
