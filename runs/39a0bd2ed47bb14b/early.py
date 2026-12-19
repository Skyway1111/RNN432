"""Earlier, disjoint starts: can the same site rule already identify susceptible paths?"""
from common import *
from risk import sites_only
from pack import write,load,MOBILE,TIMES
from score import measure,trajectories,panels,ARMS
from study import Draw,describe
import sys

START,T0 = 1705000,4096
GRID = [8192,12288]
BRANCH = 'NRSCBUVAZ'
CMP = ['SR','CS','ZA','NR','NB','UR','VR']
BLOCK,GROUP = 64,16


def blocks(n):
    assert n%BLOCK==0 and BLOCK<=n<=640
    return range(START,START+n,BLOCK)


def train(stage,n,replay):
    from acquire import Trainer,setup,store,make_init,resources,pieces,time
    kernel = setup()
    if stage=='earlycut':
        tr = Trainer(kernel,BLOCK)
    else:
        assert stage=='earlyfork'
        src = load(HERE/'earlycut.npz')
        tr = Trainer(kernel,GROUP,BRANCH)
    for first in blocks(n):
        t = time.monotonic()
        if stage=='earlycut':
            tr.start(make_init(first,BLOCK),0,first+1000000)
            out = tr.frames(0,[T0])
        else:
            parts = []
            for j in range(first,first+BLOCK,GROUP):
                k = slice(j-START,j-START+GROUP)
                tr.start(src['state'][k],T0,j+2000000,src['sites'][k])
                parts.append(tr.frames(T0,GRID))
            out = pieces(parts)
            lens = out['log'][:,:,0]
            assert abs(lens/lens[:,:1]-1).max()<1.e-5
            np.testing.assert_array_equal(out['log'][:,BRANCH.index('B'),4],0)
        print('replay' if replay else 'saved',stage,first,store(stage,first,out,replay),
              'seconds',round(time.monotonic()-t,3))
    resources()


def freeze(n):
    state = np.concatenate([load(CACHE/f'earlycut_{i}.npz',['state'])['state'][:,0] for i in blocks(n)])
    w = state[:,0]
    assert np.min((w[:,:16]>0).sum(1))>0 and np.isfinite(state).all()
    sites = sites_only(w,w)
    print('Early sites fixed from weights before intervention',START,n,digest(state,sites))
    write('earlycut',dict(state=state,sites=sites),True)


def score():
    src = load(HERE/'earlycut.npz')
    n = len(src['sites'])
    ps = panels()
    W = []
    for first in blocks(n):
        w = load(CACHE/f'earlyfork_{first}.npz',['w','log'])
        W.append(w)
    w = np.concatenate([v['w'] for v in W])
    log = np.concatenate([v['log'] for v in W])
    print('early weights',w.shape,digest(w,log))
    met = measure(w[:,:,-1],src['sites'],ps,BRANCH,CMP)
    tr = trajectories(w,src['sites'])
    np.testing.assert_array_equal(tr['growth'][:,:,-1],met['meta'])
    write('early',dict(w=w,log=log,**met,**tr),True)


def earlier():
    from study import Scores
    data = load(HERE/'early.npz')
    src = load(HERE/'earlycut.npz')
    late = load(HERE/'active.npz',['growth'])
    early = Scores(data,BRANCH,GRID)
    n = len(data['w'])
    boot = Draw(n)
    other = Draw(len(late['growth']))
    print('Fresh',START,'..',START+n-1,'cut 4096, next times',GRID,'arms',BRANCH,'preselected sites',digest(src['state'],src['sites']))
    print('Matched-length maximum absolute and relative deviations',data['log'][:,:,6:].max((0,1)))
    print('All 4096 A>3,10',*((old(src['state'][:,0])>v).sum() for v in (3,10)))
    Y,Q = [list(data['measures']).index(k) for k in ('Y','qlog')]
    act = data['growth']
    diffs = {}
    for ab in CMP:
        a,b = [BRANCH.index(s) for s in ab]
        for t,label in enumerate(GRID):
            for col,tag in [(Q,'qlog'),(Y,'Y')]:
                diffs[f'{ab} {label} {tag}'] = act[:,a,t,col]-act[:,b,t,col]
    boot.rows(diffs)
    for ab in ('SR','CS','ZA'):
        a,b = [ARMS.index(s) for s in ab]
        z = np.log1p(late['growth'][:,:,[TIMES.index(16384)],MOBILE.index('q')])[:,:,0]
        q = z[:,a]-z[:,b]
        x = diffs[f'{ab} 12288 qlog']
        boot.mean(ab+' log(1+q) 4096→12288',x,0)
        other.mean(ab+' log(1+q) 8192→16384',q)
        # Use independent draws for the 8192 cohort in the two-sample comparison.
        rng = np.random.default_rng(1712001)
        delta = q.mean()-x.mean()
        res = other.estimates(q)[1:]-rng.permutation(boot.estimates(x)[1:])
        describe(ab+' log(1+q) later minus earlier',delta,res,0 if ab=='SR' else None)
    for a in BRANCH:
        print(a,'absolute qlog Y A>3 A>10 six V acc',
              *np.round([early(a,'qlog').mean(),early(a,'Y').mean(),(early(a,'A')>3).mean(),early(a,'A10').mean(),
                         early(a,'six').mean(),early(a,'V').mean(),early(a,'acc').mean()],6))
    for ab in CMP:
        boot.rows({ab+' '+k:early.pair(ab,k) for k in ['Yall','V','HL','six','pair','HH','LL','acc']})


def check():
    d = load(HERE/'calibration.npz')
    w = d['w'][:2,[ARMS.index(a) for a in BRANCH]]
    ix = sites_only(d['state'][:2,0],d['state'][:2,0])
    np.testing.assert_array_equal(ix,d['sites'][:2])
    met = measure(w,ix,panels(),BRANCH,CMP)
    assert met['score'].shape[:3]==(2,2,len(BRANCH))
    q = trajectories(w[:,:,None],ix)
    np.testing.assert_array_equal(q['growth'][:,:,-1],met['meta'])
    print('Early design preflight OK',digest(*met.values()))


if __name__=='__main__':
    arg = sys.argv[1]
    if arg in ('earlycut','earlyfork'):
        train(arg,int(sys.argv[2]),'replay' in sys.argv)
    elif arg=='freeze':
        freeze(int(sys.argv[2]))
    elif arg=='score':
        score()
    elif arg=='report':
        earlier()
    else:
        assert arg=='check'
        check()

