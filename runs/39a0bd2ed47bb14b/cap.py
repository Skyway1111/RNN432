"""Exploratory control for unopposed excitation in the nonrecord-only branch."""
from acquire import *
from pack import write,load
from score import panels,measure
from study import Draw,describe,ratio

ARM = 'NRS'
BRANCH = 'Nrs'
PAIRED = ['sr','Ns','Nr']


def project(old,new,ids,cap,stock):
    # Limit only the selected coordinates, spending the remaining squared
    # distance on the other 429 in their original proportions.
    end = new.gather(1,ids)
    val = th.where(stock,end,th.minimum(end,cap))
    full = new-old
    full.scatter_(1,ids,0.)
    start = old.gather(1,ids)
    refund = ((end-start).square()-(val-start).square()).sum(1,True)
    scale = (1+refund.clamp_min(0)/full.square().sum(1,True).clamp_min(1.e-30)).sqrt()
    new.add_(full*(scale-1))
    new.scatter_(1,ids,val)
    return (end>val).float().sum(1,True),refund


class Capped(Trainer):
    def __init__(self,kernel):
        self.cap = th.zeros((GROUP*len(ARM),3),device='cuda')
        self.tape = th.zeros((GROUP*len(ARM),5),device='cuda',dtype=th.float64)
        super().__init__(kernel,GROUP,ARM)
        assert self.edit

    def step(self):
        w = self.w.detach()
        old = w.clone()
        super().step()
        hits,reduced = project(old,w,self.ij,self.cap,self.stock)
        length = (w-old).norm(dim=1,keepdim=True)
        target = length.reshape(self.n,-1)[:,0:1].expand(-1,len(ARM)).reshape(-1,1)
        err = (length-target).abs()
        self.tape[:,:3].add_(th.cat([length,hits,reduced],1))
        self.tape[:,3:].copy_(th.maximum(self.tape[:,3:],th.cat([err,err/target.clamp_min(1e-30)],1)))

    def start(self,state,t,seed,sites):
        super().start(state,t,seed,sites)
        self.cap.copy_(self.w.detach().gather(1,self.ij).clamp_min(0))
        self.tape.zero_()


def preflight():
    g = th.Generator().manual_seed(PILOT+78)
    n = 100
    x = th.randn(n,432,generator=g)
    ix = th.tensor([21,95,266])[None].expand(n,-1)
    cap = th.clamp(x.gather(1,ix),min=0)
    keep = (th.arange(n)%3==0)[:,None]
    new = x+th.randn(n,432,generator=g)
    target = new.clone()
    count,reduced = project(x,new,ix,cap,keep)
    th.testing.assert_close(target[keep[:,0]],new[keep[:,0]],atol=0,rtol=0)
    th.testing.assert_close((target-x).norm(dim=1),(new-x).norm(dim=1),atol=1e-5,rtol=0)
    assert (new.gather(1,ix)[~keep[:,0]]<=cap[~keep[:,0]]).all() and count.sum()>0 and reduced.min()>=0
    print('Cap feasible, stock exact, motion matched, hits',count.sum().item())


def batch(tr,first,src,sites):
    parts = []
    for j in range(0,BLOCK,GROUP):
        k = slice(j,j+GROUP)
        tr.start(src[k],CUT,first+j+2000000,sites[k])
        out = tr.frames(CUT,ACTIVE)
        tape = tr.tape.cpu().numpy().reshape(GROUP,len(ARM),5)
        e = tape[:,:,0]/tape[:,0:1,0]-1
        assert tape[:,:,3].max()<1.e-5 and np.abs(e).max()<1.e-5
        assert np.all(tape[:,0,1:]==0)
        out['caplog'] = tape
        parts.append(out)
    return pieces(parts)


def train(n,replay,skip=0):
    tr = Capped(setup())
    ids = load(HERE/'pred.npz',['sites'])['sites']
    assert n%BLOCK==0 and 0<n<=640
    for i in range(skip,n,BLOCK):
        start = time.monotonic()
        first = F+i
        ix = ids[i:i+BLOCK]
        src = saved('prefix',first,'state')[:,0]
        z = batch(tr,first,src,ix)
        active = saved('active',first)
        for key in ('w','state'):
            np.testing.assert_array_equal(z[key][:,0],active[key][:,0])
        np.testing.assert_array_equal(z['x'],active['x'])
        row = 16+16*ix[:,1:4]+ix[:,:1]
        ceiling = np.take_along_axis(src[:,0],row,axis=-1).clip(min=0)
        assert (np.take_along_axis(z['w'][:,1:],row[:,None,None],axis=-1)<=ceiling[:,None,None]).all()
        print('replay' if replay else 'saved','cap',first,store('cap',first,z,replay),
              'max errors',z['caplog'][:,:,3:].max((0,1)),'seconds',round(time.monotonic()-start,3))
    resources()


def score(n):
    ix = load(HERE/'pred.npz',['sites'])['sites'][:n]
    z = pieces([saved('cap',F+i) for i in range(0,n,BLOCK)])
    w = z['w'][:,:,-1]
    m = measure(w,ix,panels(),BRANCH,PAIRED)
    base = load(HERE/'active.npz',['w','score'])
    np.testing.assert_array_equal(w[:,0],base['w'][:n,0])
    np.testing.assert_array_equal(m['score'][:,:,0],base['score'][:n,:,0])
    write('cap',dict(**m,w=w,caplog=z['caplog']),True)


def report():
    from study import Scores
    z = load(HERE/'cap.npz')
    n = len(z['w'])
    print('Exploratory cap',F,F+n-1,'N identical to main, rs = R and S capped. S−R uncapped, s−r capped.')
    print('Mean path length, number clipped and sum of squared step refunded per seed, max abs and relative mismatch')
    for a,h in zip(BRANCH,z['caplog'].transpose(1,0,2)):
        print(a,*h[:,:3].mean(0),*h[:,3:].max(0))
    pred = load(HERE/'pred.npz',['pairs'])['pairs'][:,0]
    x = Scores(z,BRANCH,None)
    y = Scores(load(HERE/'active.npz'),ARMS,None)
    def e(a,k):
        return (x if a in BRANCH else y)(a,k)[:n]
    keys = 'raw A10 Y qlog Yall V baseOff otherV allV six pair HL LL HH acc'.split()
    for tag,ids in [('all',np.arange(n)),('high',pred[pred<n])]:
        print(tag,len(ids),'arm',*keys)
        for arm in 'NSsRrBC':
            print(arm,*[round(e(arm,k)[ids].mean(),7) for k in keys])
        b = Draw(len(ids))
        for a,c in ('SR','sr','rR','sS','Br'):
            b.rows({a+c+' '+k:(e(a,k)-e(c,k))[ids] for k in keys})
        for k in keys:
            u = (e('S',k)-e('R',k))[ids]
            v = (e('s',k)-e('r',k))[ids]
            b.mean('reduced gap '+k,u-v)
            if k in ('qlog','V','six','acc'):
                b.fraction('fraction left '+k,v,u)


if __name__=='__main__':
    arg = sys.argv[1]
    if arg=='check':
        preflight()
    elif arg=='train':
        train(int(sys.argv[2]),'replay' in sys.argv,BLOCK if 'rest' in sys.argv else 0)
    elif arg=='score':
        score(int(sys.argv[2]))
    else:
        assert arg=='report'
        report()
