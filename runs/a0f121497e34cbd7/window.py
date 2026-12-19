"""Time of sender commitment. Equal integrated learning rates, unequal realized motion."""
from acquire import keys, path, put
from report import *

NAMES = ('N','J','K','earlyJ','earlyK','lateJ','lateK')
TOTAL = np.cumsum(LR[CUT:STOP],dtype=float)
SPLIT = CUT + 1 + int(np.abs(TOTAL-TOTAL[-1]/2).argmin())
TRACK = sorted([*ACTIVE,SPLIT,SPLIT+1,SPLIT+64,SPLIT+512,SPLIT+2048])
CHECK = [TRACK.index(t) for t in ACTIVE]


def design():
    print('updates and LR mass',CUT,SPLIT,STOP,TOTAL[SPLIT-CUT-1],TOTAL[-1]-TOTAL[SPLIT-CUT-1])
    assert len(TRACK)==len(set(TRACK)) and TRACK[-1]==STOP
    assert abs(TOTAL[SPLIT-CUT-1]-TOTAL[-1]/2)<=LR[SPLIT]/2
    d = data(CACHE/'dev.npz')
    np.testing.assert_array_equal(d['ids'],sites(d['cut'][:,0]))
    for n in (0,96):
        z = data(path('active',n))
        np.testing.assert_array_equal(z['ids'],sites(data(path('ordinary',n))['cut'][:,0]))
        assert np.isfinite(z['w'][:,:3]).all()
    print('dev and held addresses agree')


def run(i):
    from train import Chain, positions, th, resources

    class Window(Chain):
        def __init__(self,idx):
            n = len(idx)
            flat = np.arange(n)[:,None]*len(NAMES)+np.arange(1,len(NAMES))
            col = np.tile(positions(idx)[:,:2],(1,3))
            self.loc = tuple(th.as_tensor(v,device='cuda') for v in (flat,col))
            self.when = th.tensor([0,0,1,1,2,2],device='cuda')
            self.total = th.zeros(n,6,3,device='cuda',dtype=th.float64)
            super().__init__(n,NAMES)

        def step(self):
            w = self.w.detach()
            before = w[self.loc]
            super().step()
            decayed = before*(1-.001*self.lr)
            use = (self.when==0)|((self.when==1)==(self.t<=SPLIT))
            after = w[self.loc]
            edited = th.where(use,decayed,after)
            w[self.loc] = edited
            diff = edited-after
            self.total.add_(th.stack((diff,diff.abs(),diff.square()),2))

    if i==-1:
        ref = data(CACHE/'dev.npz')
        src,seed = ref['cut'],DEV+301
    else:
        assert i in (0,GROUP)
        ref = data(path('active',i))
        src,seed = data(path('ordinary',i))['cut'],int(keys(i)[1])
    tr = Window(ref['ids'])
    tr.start(src,CUT,seed)
    tr.total.zero_()
    out = tr.frames(TRACK)
    dose = tr.total.cpu().numpy()
    w = out['w']
    np.testing.assert_array_equal(out['x'][:,CHECK],ref['x'])
    np.testing.assert_array_equal(w[:,:3][:,:,CHECK],ref['w'][:,:3])
    np.testing.assert_array_equal(out['state'][:,:3],ref['state'][:,:3])
    np.testing.assert_array_equal(dose[:,:2],ref['log'][:,-1,:2,:3])
    u = TRACK.index(SPLIT)+1
    np.testing.assert_array_equal(w[:,3:5,:u],w[:,1:3,:u])
    np.testing.assert_array_equal(w[:,5:,:u],w[:,[0,0],:u])
    print('exact N J K probes, snapshots, Adam state and doses. Exact untreated and full copies to split',SPLIT,'n',len(w))
    assert np.isfinite(w).all()
    put(path('window',i),w=w[:,:,u-1:],dose=dose,steps=np.array(TRACK[u-1:]))
    resources()


def pack(size):
    assert size in (GROUP,COUNT)
    blocks = [data(path('window',i)) for i in range(0,size,GROUP)]
    steps = np.array(TRACK[TRACK.index(SPLIT):])
    for z in blocks:
        np.testing.assert_array_equal(z['steps'],steps)
    put(HERE/'window.npz',w=np.concatenate([z['w'] for z in blocks]),steps=steps,
        arms=np.array(NAMES),dose=np.concatenate([z['dose'] for z in blocks]))


def endpoint(w,p,ids):
    c,j,k,_ = ids
    a,r,o = w
    q = markers(w,p,ids)
    # Differences in the physical coefficient and the representation inside each paired fork.
    h = forward(w,p.x[:,:9])
    dh = forward(w,p.donor[:,:9])-h
    b = -r[c,[j,k]]/a[c]
    pair = dh[:,[j,k]]
    lag = np.stack([np.sqrt((pair[p.lag==t]**2).mean(0)) for t in range(9)])
    return dict(edge=q['edge'][c],ep=q['Ep'],accuracy=q['model_acc'],base=q['base'],
                direct=q['direct'][2:],coef=b,held=r[c,[j,k]],repr=lag,
                term=lag*abs(b),rms=q['rms'][:,2:4],power=(pair**2).mean(0)*b**2)


def one(idx,states,p):
    c,j,k,_ = idx
    at_end = stack([endpoint(unpack(w[-1]),p,idx) for w in states])
    base = at_end.pop('base')
    at_end['answer'] = np.stack([(base==base[0]).sum(1),((base==base[0])&(base[0]!=p.y)).sum(1),
                               np.full(len(base),(base[0]!=p.y).sum())],1)
    traj = []
    for q in states:
        row = []
        for item in q:
            w = unpack(item)
            u = impulse.pulse(w)[1]
            b = -w.Wh[c]/w.Wi[c]
            value = np.sqrt((u**2).mean(0))*abs(b)
            row.append(np.r_[value.argmax(),value[j],value[k],w.Wh[c,[j,k]]])
        traj.append(row)
    at_end['traj'] = np.array(traj)
    return at_end


def score(dev=False,repeat=False):
    z = data(path('window',-1) if dev else HERE/'window.npz')
    idx = data(CACHE/'dev.npz' if dev else HERE/'active.npz')['ids']
    n = min(len(z['w']),GROUP if repeat else COUNT)
    rows = []
    for i in range(n):
        key = DEV+2170 if dev else 2176974+int(repeat)
        p = Panel([key,i],PANEL)
        rows.append(one(idx[i],z['w'][i],p))
    if not dev:
        save('timing_window'+('_repeat' if repeat else ''),rows,ids=idx[:n],steps=z['steps'],dose=z['dose'][:n])
    return dict(stack(rows),ids=idx[:n],steps=z['steps'],dose=z['dose'][:n])


def summary(z):
    c,j,k,_ = z['ids'].T
    n = len(c)
    print('Window experiment n',n,'age',STOP,'split',SPLIT,'LR mass',TOTAL[SPLIT-CUT-1],TOTAL[-1]-TOTAL[SPLIT-CUT-1])
    def lift(q):
        d = (q==j[:,None])*1.-(q==k[:,None])
        return (d[:,2::2]-d[:,1::2])/2
    def reliance(q):
        u = q[:,:,0]-q[:,:,1]
        return (u[:,2::2]-u[:,1::2])/2
    y = lift(z['edge'])
    for l,name in enumerate(('full','early','late')):
        u,v = 1+l*2,2+l*2
        show(name+' signed lift',mean(y[:,l]))
        show(name+' sender switch',mean(z['edge'][:,u]!=z['edge'][:,v]))
        show(name+' receiver switch',mean(z['ep'][:,u]!=z['ep'][:,v]))
        show(name+' mean change rate on j vs k',mean(reliance(z['direct'])[:,l]/PANEL))
        for lag,key in enumerate(('immediate','delayed')):
            show(name+' '+key+' RMS shift',mean(reliance(z['rms'][:,:,lag])[:,l]))
        print('RMS movement contrast lags 0..8',fmt(*(reliance(z['term'][:,:,t])[:,l].mean() for t in range(9))))
        print('same, representation only',fmt(*(reliance(z['repr'][:,:,t]*abs(z['coef'][:,:1]))[:,l].mean() for t in range(9))))
        print('same, direct coefficient only',fmt(*(reliance(z['repr'][:,:1,t]*abs(z['coef']))[:,l].mean() for t in range(9))))
        print(name,'mean withheld sum, L1, energy',fmt(*z['dose'][:,u-1:v].mean((0,1))))
        print(name,'agreement with N, same errors among N wrong, accuracy',fmt(
              z['answer'][:,u:v+1,0].sum()/2/n/PANEL,z['answer'][:,u:v+1,1].sum()/z['answer'][:,u:v+1,2].sum(),
              z['accuracy'][:,u:v+1].mean()))
    for a,b,name in [(2,1,'late−early'),(0,1,'full−early'),(0,2,'full−late')]:
        show(name+' signed lift',mean(y[:,a]-y[:,b]))
    show('full−early−late lift',mean(y[:,0]-y[:,1]-y[:,2]))
    switch = z['edge'][:,1::2]!=z['edge'][:,2::2]
    ans = z['answer'][:,1:].reshape(n,3,2,3).sum(2)
    show('early−late sender switch',mean(switch[:,1]*1.-switch[:,2]))
    show('late−early agreement with N',mean((ans[:,2,0]-ans[:,1,0])/(2*PANEL)))
    show('late−early exact N errors retained',ratio(ans[:,2,1]-ans[:,1,1],ans[:,1,2]))
    show('late−early task accuracy',mean((z['accuracy'][:,5:7]-z['accuracy'][:,3:5]).mean(1)))
    print('age, pulse lift, RMS contrast, signed weight difference from N, median absolute distance to N [full early late]')
    for t,age in enumerate(z['steps']):
        q = z['traj'][:,:,t]
        diff = np.stack((q[:,1::2,3]-q[:,:1,3],q[:,2::2,4]-q[:,:1,4]),2)
        print(age,fmt(*lift(q[:,:,0]).mean(0),*reliance(q[:,:,1:3]).mean(0),*diff.mean((0,2)),*np.median(abs(diff),(0,2))))


if __name__=='__main__':
    action = sys.argv[1]
    if action=='report':
        for file in sorted(HERE.glob('timing_window*.npz')):
            summary(data(file))
    elif action=='score':
        summary(score('dev' in sys.argv,'repeat' in sys.argv))
    else:
        dict(check=design,run=run,pack=pack)[action](*map(int,sys.argv[2:]))
