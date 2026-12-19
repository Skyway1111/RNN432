from assign import *
from time import perf_counter
from torch import tensor
from itertools import islice
def restore(state,data,age):
    net,opt,schedule=state
    schedule.last_epoch=age
    opt.param_groups[0]['lr']=schedule.base_lrs[0]*schedule.lr_lambdas[0](age)
    with torch.no_grad():
        sizes=[p.numel() for p in net.parameters()]
        for p,q in zip(net.parameters(),tensor(data).float().split(sizes,dim=1)):
            a,b,c=q.reshape(3,*p.shape)
            p.copy_(a)
            opt.state[p]=dict(step=tensor(float(age)),exp_avg=b.clone(),exp_avg_sq=c.clone())
    np.testing.assert_array_equal(zoo.snapshot(state),data)
def campaign_train(s,pair,maxstep=65536,short=16384,chosen=groups):
    assert maxstep in TAPS and short in TAPS and maxstep>=short>=CUT
    def target(t):
        return fname(s,('weights' if t<=short else 'long'))
    rnd=torch.Generator().manual_seed(s+1000000)
    start=0
    for stop in [short,maxstep] if maxstep>short else [short]:
        dst=target(stop);labels=chosen if stop==short else chosen[:5]
        if dst.exists():
            snap=dict(np.load(dst))
            assert tuple(snap['arms'])==labels
            np.testing.assert_array_equal(pair,snap['pair'])
            last=int(snap['steps'][-1])
            if last>=stop:
                start=stop
                continue
            start=last
            hist=list(snap['states'])
            keep=list(snap['steps'])
        else:
            snap=dict(np.load(target(short))) if start else None
            hist=[];keep=[]
        models=[setup(zoo.initialize(s),pair,name) for name in labels]
        if start:
            rnd.set_state(torch.tensor(snap['rng']))
            for (state,_,_),prev in zip(models,snap['states'][-1]):
                restore(state,prev,start)
        dt=response.rates(16,0,CUT)
        for j in range(start+1,stop+1):
            x=torch.randn(1024,10,generator=rnd)
            y=x.sort(dim=1,stable=True).indices[:,-2]
            snap_now=j in TAPS
            rows=[]
            for tag,(state,u,masks) in zip(labels,models):
                zoo.update(state,x,y)
                if j<=CUT:
                    if masks:biasmove(state[0],j,dt[j-1],state[1],masks)
                    if j==CUT and tag.startswith('G'):geometry(state[0],state[1],u)
                if snap_now:
                    z=zoo.snapshot(state)
                    if j<CUT and tag.startswith('G'):
                        factor=u.numpy()
                        z*=np.stack([factor,1/factor,1/(factor*factor)])
                    rows.append(z.astype('f'))
            if snap_now:
                assert np.isfinite(rows).all()
                hist.append(np.stack(rows));keep.append(j)
                if j>=CUT:
                    write(dst,states=np.stack(hist),rng=rnd.get_state().numpy(),steps=np.array(keep),arms=labels,pair=pair)
        start=stop
def trial():
    t=process_time()
    s=828000;pair=preselect(s)
    labels=groups
    # Recovered short and long feeds should reproduce original unbroken pilots.
    campaign_train(s,pair,2048,2048,labels)
    campaign_train(s,pair,4096,4096,labels)
    campaign_train(s,pair,8192,4096,labels)
    for arm in labels:
        orig=np.load(folder/f'{s}-{arm}-8192-2048-1.0-1.npz')
        for tag in (['weights','long'] if arm in groups[:5] else ['weights']):
            f=np.load(fname(s,tag))
            for j,age in enumerate(f['steps']):
                if age in orig['steps']:
                    ref=orig['states'][list(orig['steps']).index(age)]
                    np.testing.assert_array_equal(f['states'][j,list(f['arms']).index(arm)],ref)
    print('exact pilot states after restart',process_time()-t,flush=True)
def main(k,workers,mode):
    tic=process_time();wall=perf_counter()
    for s in TEST[k::workers]:
        keys=dict(np.load(fname(s,'pred')))
        pair=keys['pair']
        np.testing.assert_array_equal(keys['init'],zoo.flat(zoo.initialize(s)))
        if mode=='A':campaign_train(s,pair,16384)
        elif mode=='B':campaign_train(s,pair)
        else:raise RuntimeError(mode)
        print('trained',mode,s,round(process_time()-tic,2),round(perf_counter()-wall,2),flush=True)
if __name__=='__main__':
    if 'smoke' in sys.argv:trial()
    else:main(int(sys.argv[2]),int(sys.argv[3]),sys.argv[1])
