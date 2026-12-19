"""Age and conditional-error tables, all starts in acquisition order."""
import sys
from early import AGES,EARMS
from strata import MASS,CATS,CELLS,PAIRS,SCORES
from report import *


def young():
    with np.load(HERE/'early.npz') as f:
        w = f['w']
    n = len(w)
    p = np.load(HERE/'early_forecast.npz')
    sites = p['sites'][:n,:,0]
    with np.load(HERE/'cut.npz') as f:
        assigned = f['sites'][:n,0]
        pre = f['w'][:n,0,:2]
    print('Prospective assignments at earlier ages. Same natural stream to next doubling. n',n)
    boot = Draws(n)
    for q,age in enumerate(AGES):
        site = sites[:,q]
        pos = 16+17*site
        beta = -pre[np.arange(n),q,pos]
        after = -np.take_along_axis(w[:,q],pos[:,None,None,None],3)[...,0]
        raw = after.clip(-.5,1.5)
        d = p['terms'][:n,q,:2,-1].sum(1)
        veto = p['veto'][:n,q]
        negative = (beta>0)
        print('age',age,'veto mean',veto.mean(),'pre beta',beta.mean(),'pre beta>0',negative.sum(),
              'matches at 8192',np.sum(site==assigned),'dA negative',np.sum(d<0))
        print('arm mean b @64/end, n beta>0, beta>.75, onset among initially beta<=0, loss among initially beta>0')
        for k,name in enumerate(EARMS):
            neg = after[:,k,1]>0
            print(name,show(raw[:,k].mean(0)),neg.sum(),(after[:,k,1]>.75).sum(),
                  (neg&~negative).sum(),(~neg&negative).sum())
        diff = raw[:,0]-raw[:,EARMS.index('U')]
        line('early minus d_A',-d.mean(),boot.means(-d),0. if q==0 else None)
        line('early b(U)−b(N) at +64',-diff[:,0].mean(),boot.means(-diff[:,0]),0. if q==0 else None)
        live = d!=0
        hit = (diff[:,0]*d>0)
        line('sign accuracy given nonzero d_A',hit.sum()/live.sum(),boot.means(hit.astype(float))/boot.means(live.astype(float)),
             .7 if q==0 else None)
        for t in (0,1):
            print('age/horizon',age,[64,age][t])
            for a,b in [('N','U'),('V','A'),('CEs','CEh'),('sign','U'),('other','U')]:
                delta = raw[:,EARMS.index(a),t]-raw[:,EARMS.index(b),t]
                line('early b '+a+'−'+b,delta.mean(),boot.means(delta))
        for key,keep in [('positive d_A',d>0),('negative d_A',d<0),('retrospective same',site==assigned),
                         ('retrospective switch',site!=assigned)]:
            print(key,keep.sum(),show(diff[keep].mean(0)) if keep.any() else '-')


def decompose():
    z = load('strata')
    active = load('active')
    boot = Draws(len(active['scores']))
    print('Two independent 2048 rows per rank stratum. Values pooled per start. Sorted numbers and prefix orders coupled.')
    print('rank labels',' '.join(CATS),'weights *90',show(MASS*90))
    acc = z['acc'].mean(0)
    print('strict conditional accuracies; exact mixture and direct iid')
    for k,name in enumerate(CELLS):
        a = acc[:,k].mean(0)
        print(name,show(a),a@MASS,active['scores'][:,ARMS.index(name),FID.index('acc')].mean())
    diff = z['changes'].mean(0)
    for k,(a,b) in enumerate(PAIRS):
        print('\n',a,'minus',b,'per-cell probabilities followed by weighted')
        for name,x in zip(SCORES,diff[:,k].mean(0)):
            print(name,show(x),x@MASS)
        total = acc[:,CELLS.index(a)]-acc[:,CELLS.index(b)]
        ordinary = active['scores'][:,ARMS.index(a),FID.index('acc')]-active['scores'][:,ARMS.index(b),FID.index('acc')]
        for name,value in [('H weighted',total[:,0]/90),('swap weighted',total[:,1]/90),
                           ('other 88 weighted',total[:,2:]@MASS[2:]),('all weighted',total@MASS),
                           ('direct iid',ordinary),('weighted minus direct iid',total@MASS-ordinary)]:
            line(a+'−'+b+' '+name,value.mean(),boot.means(value))
        print('separate pools ΔH, ΔS, Δall')
        for panel in z['acc']:
            dx = (panel[:,CELLS.index(a)]-panel[:,CELLS.index(b)]).mean(0)
            print(dx[0],dx[1],dx@MASS)


def score_early(n):
    from score import Panel,evaluate
    p = Panel(n=2048,seed=TEST+70)
    p.site = np.random.default_rng(TEST).normal(size=(2048,10))
    w = np.load(HERE/'early.npz')['w'][:n,:,:,-1]
    sites = np.load(HERE/'early_forecast.npz')['sites'][:n]
    vals = np.stack([evaluate(w[:,k],sites[:,k],p,EARMS)[0] for k in (0,1)],1)
    assert np.isfinite(vals).all()
    print('age score',vals.shape,digest(vals))
    if n==512:
        np.save(HERE/'early_scores.npy',vals)


def age_choices():
    vals = np.load(HERE/'early_scores.npy')
    boot = Draws(len(vals))
    print('Post hoc choice assessment. 4096 new paired H/S and iid cases per endpoint, 2015080..2015083')
    for k,t in enumerate(AGES):
        tab = Table(dict(scores=vals[:,k]),EARMS,boot)
        print('end of intervention',2*t)
        for field in ['accH','accS','joint','acc','openH','e','e_adapt','selected','ties']:
            y = tab.field(field)
            print(field,'arm means',*EARMS,show(vals[:,k,:,FID.index(field)].mean(0)))
            for a,b in [('N','U'),('V','A'),('CEs','CEh')]:
                tab.trial(f'{t} {field} {a}−{b}',y[a]-y[b])


if __name__=='__main__':
    mode = sys.argv[1]
    if mode in ('early','all'):
        young()
    if mode in ('strata','all'):
        decompose()
    if mode=='score':
        score_early(int(sys.argv[2]))
    if mode in ('choices','all'):
        age_choices()
