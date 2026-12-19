"""Regrade archived per-start observations with paired percentile intervals."""
import sys

import numpy as np

from choices import SEEDS, MODELS, COLUMNS, SCORES, check_or_save
from destinations import SIMPLE_H
from forecast import SIMPLE, PRED, STATE, forecast, ridge, sustained
from probe import HERE, CACHE, TEST, STEPS, SOURCE, HASH, TARGET


def pack():
    obs = dict(np.load(CACHE/'outcomes.npz'))
    obs.update(dict(np.load(CACHE/'diagnostic.npz')))
    z = np.load(CACHE/'develop.npz')
    np.testing.assert_array_equal(z['names'],obs['names'])
    obs['develop'] = z['obs']
    repeat = [np.load(CACHE/f'iid-{k}.npz') for k in range(3)]
    np.testing.assert_array_equal(np.concatenate([z['ids'] for z in repeat]),TEST)
    obs['iid'] = np.concatenate([z['values'] for z in repeat])
    for j,seed in enumerate(SEEDS):
        z = np.load(CACHE/f'choices-{seed}.npz')
        for k,v in [('methods',MODELS),('columns',COLUMNS),('metrics',SCORES)]:
            np.testing.assert_array_equal(z[k],v)
        for k in ('scores','counts','pairs'):
            obs[k+str(j)] = z[k]
    check_or_save('observed',obs)


def resampling():
    sample = np.random.default_rng(5115000).integers(96,size=(20000,96))
    weights = np.zeros((len(sample),96))
    np.add.at(weights,(np.arange(len(sample))[:,None],sample),1)
    return np.vstack([np.ones(96),weights])/96


W = resampling()


def fmt(a):
    return ' '.join(f'{v:.7f}' for v in np.atleast_1d(a))


def ci(boot):
    lo,hi = np.percentile(boot[1:],[2.5,97.5])
    return f'{boot[0]:.6f} [{lo:.6f}, {hi:.6f}]'


def reductions(tag, loss, names, controls, others=()):
    """loss is [method, start]. Common denominators cancel in the ratios."""
    risk = W @ loss.T
    full = risk[:,names.index(PRED)]
    base = [names.index(k) for k in controls]
    best = names[base[np.argmin(risk[0,base])]]
    print(tag,'relative error reduction vs best simple',best,ci(1-full/risk[:,base].min(1)))
    for k in others:
        print('  vs',k,ci(1-full/risk[:,names.index(k)]))


def grid(f, g, repeat=False):
    names = f['names'].tolist()
    i = names.index(PRED)
    p,c = f['forecast'].transpose(3,0,1,2)
    gain = p-f['start'][None,:,:1]
    outcome = g[:,1:]-g[:,:1]
    step = np.diff(g,axis=1)
    move = np.diff(gain,axis=2,prepend=0)
    hit = sustained(g)[:,1:]
    mse = (gain-outcome)**2
    brier = (c-hit)**2
    change = (move-step)**2
    time = 21-hit.sum(1)
    expected = 21-c.sum(2)
    print('\nIndependent iid repeat' if repeat else '\nRegistered grid',*STEPS)
    print('Mean G',fmt(g.mean(0)))
    print('Mean predicted future G',fmt(p[i].mean(0)))
    print('Mean gain',fmt(outcome.mean(0)),'predicted',fmt(gain[i].mean(0)))
    print('Sustained counts',*sustained(g).sum(0),'predicted',fmt(c[i].sum(0)))
    print('Nonpositive movements',*(step<=0).sum(0))
    print('Method  mean_gain_MSE(x1e4)  timing_Brier  terminal_gain_MSE(x1e4)  adjacent_MSE(x1e4)  timing_MAE')
    for j,k in enumerate(names):
        print(k, fmt([mse[j].mean()*1e4,brier[j].mean(),mse[j,:,-1].mean()*1e4,
                      change[j].mean()*1e4,np.abs(expected[j]-time).mean()]))
    rivals = ['direct','noPolarity','noRouting'] if not repeat else ['direct']
    reductions('P1',mse.mean(2),names,SIMPLE,rivals)
    reductions('P2',brier.mean(2),names,SIMPLE,rivals)
    reductions('terminal',mse[:,:,-1],names,SIMPLE,['direct'])
    reductions('adjacent',change.mean(2),names,SIMPLE)
    if repeat:
        return
    for k in ('clock','basic','direct'):
        j = names.index(k)
        print(k,'per horizon gain MSE x1e4',fmt(1e4*mse[j].mean(0)))
        print(k,'per horizon timing Brier',fmt(brier[j].mean(0)))
        print(k,'Pearson by horizon gain',fmt([np.corrcoef(a,b)[0,1] for a,b in zip(gain[j].T,outcome.T)]))
        print(k,'Pearson by horizon level',fmt([np.corrcoef(a,b)[0,1] for a,b in zip(p[j].T,g[:,1:].T)]))
        print(k,'Pearson by horizon changes',fmt([np.corrcoef(a,b)[0,1] for a,b in zip(move[j].T,step.T)]))
        print(k,'largest gain octave correct',np.sum(step.argmax(1)==move[j].argmax(1)),
              'terminal misses flagged at P(fail)>.5',np.sum((c[j,:,-1]<.5)&~hit[:,-1]),
              'false flags',np.sum((c[j,:,-1]<.5)&hit[:,-1]))
    print('largest gain octave distribution',*np.bincount(step.argmax(1),minlength=6))
    print('timing MAE uses expected log2 first sustained time, left 15, never 21')
    print('terminal mean overprediction',ci(W@(p[i,:,-1]-g[:,-1])))
    print('terminal abs forecast errors top five. ID, warm, predicted, observed')
    for j in np.argsort(mse[i,:,-1])[:-6:-1]:
        print(2160096+j,fmt([g[j,0],p[i,j,-1],g[j,-1]]))


def choices(o,idx):
    total, v, pairs = (o[k+str(idx)] for k in ('counts','scores','pairs'))
    print('\nH panel',SEEDS[idx],'+i. Counts',*COLUMNS)
    print('all',*total.sum((0,1)))
    for t,counts in enumerate(total.sum(0)):
        print(STEPS[t+1],*counts)
    print('Method',*SCORES)
    den = total.sum((0,1))[[0,1,2,3,0,1,2,3,1,2,3]]
    for method,row in zip(MODELS,v.sum((1,2))):
        print(method,fmt(row/den))
    print('hitWrong etc condition the forecast on an error. modeWrong etc use the unrestricted mode.')
    print('moved = error differing from warm choice. new = warm correct and now wrong.')
    for j,tag in enumerate(['P3 full','P3 wrong','moved','new']):
        reductions(tag,v[:,:,:,j].sum(2),MODELS,SIMPLE_H,
                   ('local','currentPair') if j<2 else ('local',))
    for j,metric in enumerate(('full','wrong')):
        risk = W @ v[:,:,:,j].sum(2).T
        static = risk[:,MODELS.index('local')]
        print('diagnostic static local vs logits',metric,
              ci(1-static/risk[:,MODELS.index('logits')]),'vs currentPair',
              ci(1-static/risk[:,MODELS.index('currentPair')]))
    if idx==0:
        for method in ('logits','local','clock'):
            j = MODELS.index(method)
            for k in (0,1):
                print(method,SCORES[k],'by age',fmt(v[j,:,:,k].sum(0)/total[:,:,k].sum(0)))
    print('Address diagnostic. Strongest minus weakest quartile, a correct / b error / last error')
    for name,block in [('all',pairs.mean(2)),('terminal',pairs[:,:,-1])]:
        diff = block[:,1::2]-block[:,::2]
        for j,metric in enumerate(('K','warmHit','raw')):
            print(name,metric,*(ci(W@v) for v in diff[:,j].T))
        print(name,'K minus raw, a',ci(W@(diff[:,0,0]-diff[:,2,0])))


def diagnostic(o, f):
    print('\nExploratory diagnostics after opening held outcomes')
    part = o['component']
    error = part.sum((1,2))
    mse = W@(error*error)
    print('Affine transition error, exact additive decomposition of terminal Ghat−G.')
    print('Each share is E[component × error]/MSE. Signed, correlated, no causal interpretation.')
    for names,comp in [(STEPS[1:],part.sum(2)), (STATE,part.sum(1))]:
        for name,v in zip(names,comp.T):
            print(name,'signed contribution',fmt(v.mean()),'share',ci((W@(v*error))/mse))
    print('Terminal MSE fraction after revealing the indicated state once at that age')
    print('Age   G only / other five only / all six')
    for age,x in zip(STEPS[1:-1],o['restart'].transpose(1,2,0)):
        print(age,*(ci((W@(v*v))/mse) for v in x[1:]))
    g = o['obs'][:,:,0]
    print('Same-age diagnostic. Regress terminal G on current G using development only,')
    print('same ridge 1 as current. Full restart MSE, scalar MSE (x1e4), relative reduction.')
    train = o['develop']
    for t in range(1,6):
        scalar = ridge(train[:,t,:1],train[:,-1,0],g[:,t:t+1],1)-g[:,-1]
        sse = W@(scalar**2)
        all_sse = W@(o['restart'][:,t-1,3]**2)
        print(STEPS[t],fmt([all_sse[0]*1e4,sse[0]*1e4]),ci(1-all_sse/sse))
    names = f['names'].tolist()
    p = f['forecast'][...,0]
    pred = np.concatenate([np.broadcast_to(g[:,:1],(len(names),len(g),1)),p],2)
    ages = o['ages']
    z = np.log2(ages)-14
    j = z.astype(int)
    t = z-j
    estimate = pred[:,:,j]*(1-t)+pred[:,:,j+1]*t
    raw = (estimate-o['interG'])**2
    by_age = np.stack([raw[:,:,j==k].mean(2) for k in range(6)],2)
    print('13 intermediate snapshots. Linear interpolation in log age. Equally weighted octaves.')
    print('steps',*ages)
    print('actual mean G',fmt(o['interG'].mean(0)))
    for k in ['clock','basic','direct']:
        print(k,'by octave MSE x1e4',fmt(by_age[names.index(k)].mean(0)*1e4))
    reductions('intermediate',by_age.mean(2),names,SIMPLE,['direct'])
    grid = np.r_[STEPS,ages]
    dense = sustained(np.column_stack([g,o['interG']])[:,grid.argsort()])
    print('coarse sustained labels overturned by extra snapshots',
          *(dense[:,np.isin(np.sort(grid),STEPS)]!=sustained(g)).sum(0))
    print('warm quartiles. Name, bin, mean warm G, terminal G, missed by terminal')
    for name in ('G','swapcos','allcount'):
        j = o['names'].tolist().index(name)
        for b,ix in enumerate(np.array_split(o['obs'][:,0,j].argsort(),4)):
            print(name,b,fmt(g[ix].mean(0)[[0,-1]]),np.sum(g[ix,-1]<TARGET))


def report():
    f = dict(np.load(HERE/'sealed.npz'))
    o = dict(np.load(HERE/'observed.npz'))
    np.testing.assert_array_equal(f['ids'], TEST)
    np.testing.assert_array_equal(f['start'],o['obs'][:,0])
    predictions = forecast(o['develop'],f['start'],o['names'].tolist())
    np.testing.assert_array_equal(list(predictions),f['names'])
    np.testing.assert_allclose(np.stack(list(predictions.values())),f['forecast'],atol=1e-11,rtol=1e-11)
    print('revision-clock #2117 caa5097597ff54d2  seal 5f8e6fd2992c157ee476d746f24a0d272da50ba2')
    print(SOURCE,'SHA256',HASH)
    print('Ordinary M16,10 Gaussian B1024 FP32 AdamW. Development 2160000..2160095, test 2160096..2160191.')
    print('All retained. No retraining. PCG64 5110000+i, 16384 prefixes × both orders × three conditional strata.')
    print('PCG64 5115000. Paired start bootstrap 20000, 95% pointwise percentile, best simple reselected.')
    print('P1/P2 target >5% relative reduction. P3 both >0. Positive favors clock. See spec.txt for definitions.')
    print('Development sustained counts',*sustained(o['develop'][:,:,0]).sum(0))
    print('G threshold',TARGET,'log2 grid 14..20. Earlier archive and aggregates known, holdout by learner only.')
    grid(f,o['obs'][:,:,0])
    grid(f,o['iid'][:,0],True)
    diff = o['iid'][:,0]-o['obs'][:,:,0]
    print('Torch iid 5112000+i N=131072. RMS vs stratified G',fmt(np.sqrt((diff*diff).mean(0))))
    print('Mean within-start iid SE',fmt(o['iid'][:,1].mean(0)))
    print('Threshold disagreement counts',*((o['iid'][:,0]>=TARGET)!=(o['obs'][:,:,0]>=TARGET)).sum(0))
    for j in range(2):
        choices(o,j)
    diagnostic(o,f)


if __name__=='__main__':
    if 'pack' in sys.argv:
        pack()
    report()
