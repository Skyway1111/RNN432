from carrier_moves import *
from copy import deepcopy
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import torch
from time import perf_counter
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
groups=('N','P+','P-','S+','S-','A+','A-','R+','R-','G+','G-')
folder=root/'acts';folder.mkdir(exist_ok=True)
def scales(pair,arm,dose=1.):
    if arm=='N':return np.ones(432)
    direction=1 if arm[1]=='+' else -1
    # sign plus assigns higher learning rate to the direct input of the first unit
    t=mobility(*pair,-direction*dose)
    A=part(t,'a');R=part(t,'rx')
    return dict(A=A,R=R,P=A/R,S=A*R,G=t)[arm[0]]
def geometry(net,adam,factor):
    start=0
    with torch.no_grad():
        for p in net.parameters():
            x=factor[start:start+p.numel()].view_as(p)
            p.mul_(x)
            if p in adam.state:
                adam.state[p]['exp_avg'].div_(x)
                adam.state[p]['exp_avg_sq'].div_(x*x)
            start+=p.numel()
def biasmove(net,step,lr,adam,masks):
    with torch.no_grad():
        alpha=-lr/(1-.9**step)
        beta=(1-.999**step)**.5
        for p,z in masks:
            m=adam.state[p]['exp_avg']
            denom=adam.state[p]['exp_avg_sq'].sqrt().div_(beta).add_(1e-8)
            p.addcdiv_(m*z,denom,value=float(alpha))
def setup(net,pair,arm,dose=1.):
    st=zoo.training(net);u=torch.tensor(scales(pair,arm,dose),dtype=torch.float32)
    shifts=[]
    if arm[0]=='G':
        geometry(net,st[1],1/u)
    elif arm!='N':
        sizes=[p.numel() for p in net.parameters()]
        shifts=[(p,v.view_as(p)-1) for p,v in zip(net.parameters(),u.split(sizes)) if not torch.all(v==1)]
    return st,u,shifts
def training(s,net,pair,arm,stops,cut=2048,dose=1.,stream=1,check=False):
    state,u,masks=setup(net,pair,arm,dose)
    g=torch.Generator().manual_seed(s+1000000*stream)
    out=[];first=None
    dt=response.rates(16,0,cut)
    distance=rank=0.
    for j in range(1,stops[-1]+1):
        x=torch.randn(1024,10,generator=g)
        y=x.sort(dim=1,stable=True).indices[:,-2]
        if check and j<=cut:pre=zoo.snapshot(state) if j>1 else zoo.flat(net)
        zoo.update(state,x,y)
        if j<=cut:
            if masks:biasmove(net,j,dt[j-1],state[1],masks)
            if check:
                q,m,v=zoo.snapshot(state)
                lr=dt[j-1];prev=pre[0] if j>1 else pre
                eps=1e-8
                factor=1. if arm[0]=='G' else u.numpy()
                expect=prev*(1-.001*lr)-lr*factor*(m/(1-.9**j))/(np.sqrt(v/(1-.999**j))+eps)
                np.testing.assert_allclose(q,expect,atol=2e-7,rtol=3e-7)
            if j==cut and arm[0]=='G':geometry(net,state[1],u)
        if j in stops:
            z=zoo.snapshot(state)
            if j<cut and arm[0]=='G':
                v=u.numpy()
                z*=np.stack([v,1/v,1/(v*v)])
            out.append(z)
    w=np.stack(out)
    assert np.isfinite(w).all()
    return w
def check():
    seed=865000
    pair=(9,1)
    for arm in groups:
        net=zoo.initialize(seed)
        check0=training(seed,net,pair,arm,[1,8,16,24],cut=16,check=True)
        np.testing.assert_array_equal(check0[0,0],ordinary(seed,0)[0])
    net=zoo.initialize(seed)
    tic=process_time()
    a=training(seed,net,pair,'N',[512,1024,2048,4096])
    for z,t in zip(a,[512,1024,2048,4096]):np.testing.assert_array_equal(z,ordinary(seed,t))
    print('all arms ok cpu per 4096',process_time()-tic,flush=True)
    g=torch.Generator().manual_seed(7)
    x=torch.randn(2048,10,generator=g)
    y=x.argsort(1)[:,-2]
    a,b=zoo.initialize(seed),zoo.initialize(seed)
    st,u,_=setup(a,pair,'G+')
    left=zoo.training(b)
    def vals(net):return net[1](net[0](x[...,None])[0])
    with torch.no_grad():torch.testing.assert_close(vals(a),vals(b),rtol=0,atol=0)
    for t in range(1,65):
        lr=left[1].param_groups[0]['lr']
        zoo.update(st,x,y);zoo.update(left,x,y)
        p,m,v=zoo.snapshot(st)
        target,base=m*u.numpy()**-1,v*u.numpy()**-2
        vec=zoo.snapshot(left)
        if t==1:
            np.testing.assert_array_equal(base,vec[2])
            np.testing.assert_array_equal(target,vec[1])
            assert lr==0
        geometry(b,left[1],1/u)
        # step t2 onward remain in stock transformed coordinates
        break
    for t in range(2,65):
        zoo.update(st,x,y);zoo.update(left,x,y)
    np.testing.assert_array_equal(zoo.snapshot(st),zoo.snapshot(left))
    print('exact stock after rescaling, 64 steps',flush=True)
def testtrain(g,arms,stops,cut=2048,dose=1.,stream=1):
    jobs=[]
    for s in g:
        pair=preselect(s)
        for name in arms:jobs.append((s,zoo.initialize(s),pair,name,stops,cut,dose,stream))
    tic=process_time();wall=perf_counter()
    def step(job):
        s,net,pair,arm,stops,cut,dose,stream=job
        fn=folder/f'{s}-{arm}-{stops[-1]}-{cut}-{dose}-{stream}.npz'
        if not fn.exists():
            z=training(*job)
            np.savez(fn,states=z,pair=pair,steps=stops)
        return s,arm
    with ThreadPoolExecutor(2) as pool:
        for i,(s,a) in enumerate(pool.map(step,jobs)):
            print(i,s,a,process_time()-tic,perf_counter()-wall,flush=True)
def display(g,arms,stops,cut=2048,dose=1.,stream=1):
    rs=[];ids=[]
    for s in g:
        ids.append(preselect(s))
        seq=[]
        for a in arms:
            p=np.load(folder/f'{s}-{a}-{stops[-1]}-{cut}-{dose}-{stream}.npz')
            seq.append(p['states'][:,0])
        rs.append(np.stack(seq))
    W=np.stack(rs)
    ids=np.array(ids)
    for i,t in enumerate(stops):
        tab=[[signal(p) for p in y] for y in W[:,:,i]]
        for q in ('leverage','instant','error','veto','size'):
            z=np.array([[m[q] for m in row] for row in tab])
            j=z.argmax(-1)
            jp=(j==ids[:,:1]).astype(float)-(j==ids[:,1:]).astype(float)
            print(t,q,'j',(j==ids[:,:1]).sum(0),'k',(j==ids[:,1:]).sum(0),'lift',.5*(jp[:,1::2]-jp[:,2::2]).mean(0))
            if q=='instant':
                c=np.take_along_axis(z,j[:,:,None],axis=-1)[:,:,0]
                print('rmse',np.median(np.sqrt(-c),axis=0).round(4))
    print('last picks',j)
if __name__=='__main__':
    if sys.argv[1]=='smoke':check()
    else:
        num=int(sys.argv[2]);g=range(828000,828000+num)
        arms=groups if 'all' in sys.argv else groups[:5]
        stops=[1024,2048,4096,8192]
        if sys.argv[1]=='train':testtrain(g,arms,stops)
        display(g,arms,stops)
