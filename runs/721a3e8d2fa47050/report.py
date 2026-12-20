"""All named effects are paired differences in probability units."""
import numpy as np
from metrics import Stats, band, chord, contrasts, crossings, curve, emulators, h, mse, sample
from experiment import BASE, CELLS, DOSES, MEMORY, SHAMS, TAPS, C
from common import HOME, load

def fixed_split(p, d, k):
    y = curve(d,k)
    f = curve(p,k)
    index = len(y)//2
    s = Stats(index,5539010)
    x = np.c_[np.ones(len(y)), contrasts(p['level'][:,0])[:,:2]]
    def fit(z,target):
        return z @ np.linalg.lstsq(z[:index],target[:index],rcond=None)[0]
    candidates = {'rollout':f, 'OLS release G,A':fit(x,y), 'mean':np.tile(y[:index].mean(0),(len(y),1)),
                  'calibrated':np.stack([fit(np.c_[np.ones(len(f)),v],u) for v,u in zip(f.T,y.T)],axis=1)}
    ref = y[index:]
    for name,v in candidates.items():
        z = v[index:]
        print(f'  {name:16} integrated MSE/zero, h MSE, signs',s.ratio(mse(z,ref),mse(0,ref)),
              s.mean((h(z)-h(ref))**2),s.mean((z*ref>0).mean(1)))
    print('  rollout MSE / OLS',s.ratio(mse(f[index:],ref),mse(candidates['OLS release G,A'][index:],ref)))
    print('  h directly regressed on release G,A MSE',s.mean((fit(x,h(y))[index:].clip(0,1)-h(ref))**2))

def threshold_report(p, d, k, s):
    f,y = curve(p,k), curve(d,k)
    key = 'GA'[k]
    hp,hy = h(f),h(y)
    fp,fy = h(s.B@f),h(s.B@y)
    print('\n',key,'pooled forecast h, observed h, error',band(fp),band(fy),band(fp-fy))
    z = .52 if k==0 else .5
    print('  pooled absolute error vs fixed',z,'and forecast advantage over fixed',band(abs(z-fy)),band(abs(z-fy)-abs(fp-fy)))
    print('  pooled forecast and observed means, sign counts')
    for i,c in enumerate(C):
        print(f'  {c:4.2f}',s.mean(f[:,i]),s.mean(y[:,i]),'MAE',s.mean(abs(f[:,i]-y[:,i])),
              'sign',s.mean(f[:,i]*y[:,i]>0),'pos count forecast vs observed',sum(f[:,i]>0),sum(y[:,i]>0))
    print('  mean h forecast vs observed',s.mean(hp),s.mean(hy))
    cp,cy = crossings(f),crossings(y)
    print('  rows forecast, cols observed, order positive everywhere, none, down, up, multiple')
    print(np.stack(cp).astype(int) @ np.stack(cy).T)
    print('  strictly decreasing count forecast, observed',sum((np.diff(f,axis=1)<0).all(1)),sum((np.diff(y,axis=1)<0).all(1)))
    print('  MAE h all',s.mean(abs(hp-hy)),'correlation',round(np.corrcoef(hp,hy)[0,1],6))
    for label,mask in [('true descending',cy[2]),('both descending',cy[2]&cp[2])]:
        if mask.any():
            print('  conditional',label,sum(mask),'MAE full vs fixed, within .15',
                  *np.round([abs(hp-hy)[mask].mean(),abs(z-hy)[mask].mean(),
                             (abs(hp-hy)[mask]<.15).mean()],7))
    print('  h MSE fixed',z,s.mean((z-hy)**2))
    print('  absolute integrated MSE x 1e6 forecast vs rank1',s.mean(1.e6*mse(f,y)),s.mean(1.e6*mse(emulators(p,k)['rank1'],y)))
    print('  method | integrated MSE / zero, equal-grid MSE / zero, sign rate, h MSE, h MSE / fixed')
    for name,m in emulators(p,k).items():
        v = (h(m)-hy)**2
        print(f'  {name:12}',s.ratio(mse(m,y),mse(0,y)),
              s.ratio(((m-y)**2).mean(1),(y*y).mean(1)),s.mean((m*y>0).mean(1)),
              s.mean(v),s.ratio(v,(z-hy)**2))
    print('  rollout integrated MSE / rank1, h MSE / endpoint chord',
          s.ratio(mse(f,y),mse(emulators(p,k)['rank1'],y)),
          s.ratio((hp-hy)**2,(h(chord(f))-hy)**2))
    print('  chord max absolute interior residual actual, forecast',
          s.mean(abs(chord(y)-y).max(1)),s.mean(abs(chord(f)-f).max(1)))
    print('  Regression frozen to first half, evaluated on latter half')
    fixed_split(p,d,k)

def detail(p, d, s):
    print('\nControls. Recurrent rescue = c0 minus ordinary. All lifts vs ordinary.')
    v = curve(d,0)
    ref = v[:,0]-v[:,-1]
    m = sample(d,'all_m')-v[:,-1]
    for name in ('c0',*MEMORY,*SHAMS):
        u = sample(d,name)-v[:,-1]
        a = sample(d,name,1)-sample(d,'ordinary',1)
        print(f'  {name:12}',s.mean(u),s.mean(a),'G lift / c0',s.ratio(u,ref))
    print('  recurrent share of all m',s.ratio(ref,m),'joint minus parts',s.mean(m-ref-sample(d,'outside_m')+v[:,-1]))
    print('  c0 versus ordinary positive lift count G,A',sum(ref>0),sum(sample(d,'c0',1)>sample(d,'ordinary',1)))
    print('  dose weights K affine error max',d['affine'].max(),'K0 relative norm error',s.mean(d['proxy_error']))
    print('  K0 ex-post G and A MAE',*[s.mean(abs(sample(d,'proxy',k)-sample(d,'c0',k))) for k in range(2)])
    print('  matched R length and angle residuals',d['control_error'].max(0),'step-length ratio percentiles',np.quantile(d['length'],[.05,.5,.95]))
    print('  CE validation means + − gap. Each dose used fresh Gaussian validation histories common across forks.')
    for label,u in zip(BASE,d['ce'].transpose(1,0,2)):
        print(f'  {label:12}',np.round(u.mean(0),7),s.mean(u[:,0]-u[:,1]))
    print('  G and A by final lower, middle, higher band. Pair switches, direct leader swaps, last, other, gains, losses, wrong-wrong, G contributions.')
    for label in BASE:
        j = list(d['names']).index(label)
        print(f'  {label:12}',np.round(contrasts(d['level'][:,j]).mean(0)[3:],7),np.round(d['switches'][:,j].mean(0),7))
    print('\nPersistence. Each cell shows G, A, G and A lifts vs ordinary, signed G lift / c0 at +2.')
    for j in TAPS:
        effects = {}
        for cell in CELLS:
            c = f'{j}_{cell}'
            val = np.stack([sample(d,c,k) for k in range(2)])
            delta = val-np.stack([sample(d,f'{j}_ordinary',k) for k in range(2)])
            effects[cell] = delta
            print(f'  {c:12}',*[s.mean(z) for z in (*val,*delta)],s.ratio(delta[0],ref))
        print('  joint minus weights G,A',*[s.mean(z) for z in effects['both']-effects['weights']])
        print('  interaction G,A',*[s.mean(z) for z in effects['both']-effects['weights']-effects['moment']])
    print('  vs native unedited sibling. Native G,A then G,A difference per sign and mean A difference')
    for j,t in enumerate((0,1,2,*TAPS)):
        labels = {0:('release',),1:('first',),2:('ordinary','c0')}.get(t,tuple(f'{t}_{k}' for k in CELLS))
        native = d['native'][:,j,:2]
        for label in labels:
            u = d['level'][:,list(d['names']).index(label),:,:2]-native[:,None]
            print(f'  {label:14}',np.round(native.mean(0),7),np.round(u.mean(0).ravel(),7),s.mean(u[:,:,1].mean(1)))
    print('  c0 vs ordinary mean over signs at +2, G then A')
    avg = d['level'][:,DOSES,:,:2].mean(2)
    print('  ',*[s.mean(v) for v in (avg[:,0]-avg[:,-1]).T])
    print('  all levels by cell. Columns G+, G−, A+, A−, switch rate, projection on release difference, D projection')
    for j,label in enumerate(d['names']):
        print(f'  {label:14}',np.round(np.r_[d['level'][:,j,:,:2].mean(0).T.ravel(),
                      d['switches'][:,j,0].mean(),d['proj'][:,j].mean(),d['metric'][:,j].mean()],8))

def review(name):
    p,d = [load(HOME/f'{stage}_{name}.npz') for stage in ('prior','live')]
    np.testing.assert_array_equal(p['ids'],d['ids'])
    s=Stats(len(p['ids']))
    print('\n',name,len(p['ids']),'learners',p['ids'][[0,-1]],'age',p['age'])
    if name=='main':
        s.family(p,d)
    print('release, first, and second-step dose rows. Hard G, A, B. Sign counts. Euclidean projection.')
    for j,label in enumerate(BASE):
        z = contrasts(d['level'][:,j])
        print(f'  {label:12}',*[s.mean(zk) for zk in z[:,:3].T],(z[:,:2]>0).sum(0),s.mean(d['proj'][:,j]))
    print('D-metric projection check. MSE versus zero, methods use simulated +1 only or both.')
    target = d['metric'][:,DOSES]
    x = p['metric'][:,1,None]
    for method,v in [('collinear',x*x+.9*C*(x-1)),('self-adjoint',p['symmetric']),('rollout',p['metric'][:,DOSES])]:
        print(f'  {method:14}',s.ratio(mse(v,target),mse(0,target)),np.round(v.mean(0),6))
    print('  observed',np.round(target.mean(0),6))
    for k in (0,1):
        threshold_report(p,d,k,s)
    if name=='main':
        detail(p,d,s)
    return p,d,s

def transfer(p,d,pe,de,s):
    np.testing.assert_array_equal(d['ids'],de['ids'])
    print('\nAge transfer. Earlier minus later. Predictions recomputed independently at both releases.')
    for k,key in enumerate('GA'):
        f,y,fe,ye = [curve(z,k) for z in (p,d,pe,de)]
        pred = h(s.B@fe)-h(s.B@f)
        obs = h(s.B@ye)-h(s.B@y)
        print(key,'pooled h forecast shift, observed shift, error',band(pred),band(obs),band(pred-obs))
        print('  individual h correlation across ages, forecast and observation',np.corrcoef(h(f),h(fe))[0,1],np.corrcoef(h(y),h(ye))[0,1])
        print('  later h MSE using earlier forecast, earlier measured h, updated forecast',*[s.mean((h(y)-h(v))**2) for v in (fe,ye,f)])
        print('  updated MSE / earlier observed h MSE',s.ratio((h(y)-h(f))**2,(h(y)-h(ye))**2))

def independent(p,d,s):
    a = load(HOME/'audit.npz')
    np.testing.assert_array_equal(a['ids'],p['ids'])
    print('\nIndependent checks on all primary arms and doses')
    print('  max stock Wmv, CE, CE match, length, distance, slope, first W, +2 W',a['stock'].max(0))
    print('  max half-space minus envelope G,A,B and sign disagreements',a['gaps'].max(0),a['disagree'].sum(0))
    for k,label in enumerate(('G','A')):
        x = contrasts(a['iid'])[...,k]
        y = curve(d,k)
        print('  direct iid',a['n'],label,'pooled h',band(h(s.B@x)),'c0 lift',s.mean(x[:,0]-x[:,-1]))
        for c,u,v in zip(C,x.T,y.T):
            print('  ',c,s.mean(u),'iid − integrated',s.mean(u-v))

def components(y):
    # Balanced two-way random effects at fixed learner. No truncation of negative estimates.
    k,l = y.shape[1:]
    u,v = y.mean(2),y.mean(1)
    g = y.mean((1,2))
    err = y-u[:,:,None]-v[:,None,:]+g[:,None,None]
    i = (err**2).sum((1,2))/((k-1)*(l-1))
    b = u.var(1,ddof=1)-i/l
    e = v.var(1,ddof=1)-i/k
    return g,b,e,i

def reliability(p,d,s):
    r = load(HOME/'cross.npz')
    np.testing.assert_array_equal(r['ids'],p['ids'])
    z = contrasts(r['level'])
    np.testing.assert_array_equal(z[:,0,0],contrasts(d['level'][:,DOSES])[:,:,:3])
    print('\nCrossed repeated futures',r['futures'],'by prefix panels',r['panels'])
    for k,key in enumerate(('G','A')):
        y = z[...,k]
        forecast = curve(p,k)
        hp = h(forecast)
        fixed = .52 if k==0 else .5
        print(key,'pooled h by future and panel')
        print(np.round(h(y.mean(0)),6))
        for label,x in [('first',y[:,0,0]),('redraw 1',y[:,1,1]),('redraw 2',y[:,2,2]),('mean',y.mean((1,2)))]:
            m = h(x)
            print(label,'pooled h, h MAE, h MSE / fixed, signs, number down',
                  band(h(s.B@x)),s.mean(abs(m-hp)),s.ratio((m-hp)**2,(m-fixed)**2),
                  s.mean((x*forecast>0).mean(1)),sum(crossings(x)[2]))
        v = h(y)
        risk = lambda q: ((v-np.asarray(q)[:,None,None])**2).mean((1,2))
        baseline = risk(np.full(len(hp),fixed))
        print('  h MSE across all nine cells / fixed, forecast and chord',
              s.ratio(risk(hp),baseline),s.ratio(risk(h(chord(forecast))),baseline))
        print('  h redraw MAE against first, MAE averaged h vs h of average',
              s.mean(abs(v[:,1,1]-v[:,0,0])),s.mean(abs(v.mean((1,2))-h(y.mean((1,2))))))
        print('  single-realization MSE, future, evaluation, interaction, residual vs within-learner floor')
        for label,a,f in [('h',v,hp),('c0',y[...,0],forecast[:,0]),('c50',y[...,2],forecast[:,2]),
                          ('ordinary',y[...,-1],forecast[:,-1]),('lift',y[...,0]-y[...,-1],forecast[:,0]-forecast[:,-1])]:
            g,b,e,i = components(a)
            m = ((a-f[:,None,None])**2).mean((1,2))
            scale = 1 if label=='h' else 1.e6
            print(f'  {label:12} x{scale:g}',*[s.mean(x*scale) for x in (m,b,e,i,m-b-e-i)])
            noise = b/a.shape[1]+e/a.shape[2]+i/(a.shape[1]*a.shape[2])
            between = g.var(ddof=1)-noise.mean()
            if label=='h':
                print('  shares of within-learner variability due to future, panel, interaction',
                      *[s.ratio(z,b+e+i) for z in (b,e,i)])
            print('  estimated between-learner variance, reliability',round(scale*between,8),
                  round(between/(between+(b+e+i).mean()),5))
        print('  transfer of downward crossing membership on two diagonal draws')
        print(np.stack(crossings(y[:,0,0])).astype(int)@np.stack(crossings(y[:,1,1])).T)

if __name__ == '__main__':
    p,d,s = review('main')
    pe,de,_ = review('earlier')
    transfer(p,d,pe,de,s)
    independent(p,d,s)
    reliability(p,d,s)
    import action
    action.report(p,s)
    import tail
    tail.report(d,s)
