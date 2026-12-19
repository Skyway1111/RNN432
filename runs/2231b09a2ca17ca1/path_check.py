"""Unbroken stock CPU replays from identical anchors, including the worst and best P4 forecasts."""
from cohort import *
from az import zoo
from time import process_time

ARMS=('N','D','C','P','Q','DP','DQ')
CASES=(0,389,414)
GRID=(512,1024)


def record():
    from train import Chain,init,th,resources
    tr=Chain(GROUP,ARMS)
    for i in CASES:
        g=i//GROUP*GROUP
        j=i%GROUP
        tr.start(init(INIT+g,GROUP),0,TRAIN+g,panel(g))
        raw=th.empty(GRID[-1],512,21,device='cuda')
        held=[load(file(k,g)) for k in ('main','select')]
        saved=[]
        for t in range(GRID[-1]):
            tr.graph.replay()
            raw[t,:,:10]=tr.x[j,0]
            raw[t,:,10:20]=tr.x[j,1]
            raw[t,:,20]=tr.coin[j]
            if t+1 in GRID:
                state=tr.state()[j]
                for a,y in zip(ARMS,state):
                    z=held[int('P' in a or 'Q' in a)]
                    np.testing.assert_array_equal(y,z['snap'][j,list(z['arms']).index(a),MARKS.index(t+1)])
                saved.append(state)
        print('full W,m,v matched previously held states',INIT+i)
        put(file('trace',i),raw=raw.cpu().numpy(),state=np.array(saved),mask=panel(g)[j],arms=ARMS)
        del held,raw
    resources()


def independent(raw,mask,seed):
    import torch as th
    th.set_num_threads(1)
    nets={key:zoo.initialize(seed).double() for key in ARMS}
    ordinary={a:zoo.training(net) for a,net in nets.items() if len(a)==1}
    moments={a:th.zeros((2,432),dtype=th.float64) for a in nets if len(a)>1}
    def grad(net,x,y):
        last=net[0](x[...,None])[1][0]
        loss=th.nn.functional.cross_entropy(net[1](last),y)
        return th.cat([q.flatten() for q in th.autograd.grad(loss,tuple(net.parameters()))])
    def snapshot(key):
        if key in ordinary:return zoo.snapshot(ordinary[key])
        return np.vstack((zoo.flat(nets[key]),moments[key].numpy()))
    prior=th.as_tensor([(mask>>j)&1 for j in range(10)],dtype=th.bool)
    checkpoints=[]
    for t,arr in enumerate(raw):
        x=th.tensor(arr[:,:10],dtype=th.float64)
        partner=th.tensor(arr[:,10:20],dtype=th.float64)
        coin=th.tensor(arr[:,20],dtype=th.float64)
        y,k=x.sort(1,descending=True)
        right=th.where(y[:,0]-y[:,1]<=y[:,1]-y[:,2],k[:,0],k[:,2])
        row=th.arange(512)
        left=k[:,1]
        z=x.clone()
        z[row,left],z[row,right]=x[row,right],x[row,left]
        bad=(y[:,1:]==y[:,:-1]).any(1)
        z[bad]=x[bad]
        # Toss an independent fair bit on mixed-color pairs.
        flags=th.where((coin*8).long()%2==0,prior[left]|prior[right],prior[left]&prior[right])
        examples=dict(N=partner,D=x,C=z,P=th.where(flags[:,None],z,x),Q=th.where(flags[:,None],x,z))
        epoch={}
        for arm,b in examples.items():
            q=th.cat((x,b))
            labels=th.sort(q,dim=1,stable=True).indices[:,-2]
            epoch[arm]=q,labels
            zoo.update(ordinary[arm],q,labels)
        for name,(m,v) in moments.items():
            net=nets[name]
            q,labels=epoch[name[1]]
            g=grad(net,q[:512],labels[:512])
            p=grad(net,q,labels)
            m.lerp_(g,.1)
            v.mul_(.999).addcmul_(p,p,value=.001)
            rate=.01*min(t/16384,1)*max(.01,.01**(2*t/1048576))
            w=th.nn.utils.parameters_to_vector(net.parameters()).detach()
            out=(1-rate*.001)*w-rate*(m/(1-.9**(t+1)))/(th.sqrt(v/(1-.999**(t+1)))+1.e-8)
            th.nn.utils.vector_to_parameters(out,net.parameters())
        if t+1 in GRID or t+1==len(raw):checkpoints.append(np.stack([snapshot(a) for a in ARMS]))
    return np.stack(checkpoints)


def smoke():
    start=process_time()
    rng=np.random.default_rng(DEV+1910)
    q=rng.normal(size=(24,512,21)).astype('f')
    q[:,:,20]=rng.random((24,512))
    z=independent(q,31,DEV+1911)
    assert np.isfinite(z).all() and z.shape==(1,len(ARMS),3,432)
    print('7 stock CPU paths',z.shape,'CPU',process_time()-start)


def compare():
    out=[]
    for i in CASES:
        src=load(file('trace',i))
        q=independent(src['raw'],int(src['mask']),INIT+i)
        assert np.isfinite(q).all()
        out.append((q,src['state']))
        print('case',INIT+i,'CPU',process_time())
    a,b=zip(*out)
    put(ROOT/'stock_check.npz',seeds=np.array(CASES)+INIT,steps=GRID,arms=np.array(ARMS),
        state=np.stack(a),reference=np.stack(b))


def report():
    chk=load(ROOT/'stock_check.npz')
    old=[load(ROOT/(key+'_early.npz')) for key in ('main','select')]
    for i,q,ref in zip(CASES,chk['state'],chk['reference']):
        for j,a in enumerate(ARMS):
            d=old[int('P' in a or 'Q' in a)]
            np.testing.assert_array_equal(ref[:,j,0],d['w'][i,list(d['arms']).index(a)])
        for k,t in enumerate(GRID):
            print('unbroken FP64 CPU vs FP32 device',INIT+i,t,'columns max W,m,v',*ARMS)
            print(np.max(abs(q[k]-ref[k]),axis=-1))
            for a,b in [('P','Q'),('DP','DQ'),('C','D')]:
                def diff(x):return x[k,ARMS.index(a),0]-x[k,ARMS.index(b),0]
                print('contrast',a,b,'relative error',np.linalg.norm(diff(q)-diff(ref))/np.linalg.norm(diff(ref)))
        x=np.random.default_rng([TEST+i,1]).normal(size=(16384,10))
        for arm in ('DP','DQ'):
            j=ARMS.index(arm)
            a,b=[field.states(unpack(d[0,j,0]),x)[1].argmax(1) for d in (q,ref)]
            print('at 512',arm,'disagree',np.mean(a!=b),'choice vectors',np.bincount(a,minlength=10),np.bincount(b,minlength=10))


if __name__=='__main__':
    dict(smoke=smoke,record=record,compare=compare,report=report)[sys.argv[1]]()
