"""CPU-only analysis and independent audit of the saved trajectories."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE/'.cache'
BASE = 16384
END = 2**20
N_TEST = 32768
BOOT = 20000
np.set_printoptions(precision=7, linewidth=145, suppress=False)


def pack():
    out = dict(seeds=np.arange(5551000,5551016))
    audit = []
    for i,s in enumerate(out['seeds']):
        with np.load(CACHE/f'main-{s}.npz') as a, np.load(CACHE/f'progress-{s}.npz') as b:
            assert np.array_equal(a['sg'],b['sg']) and np.array_equal(a['t'],b['t'])
            audit.append(b['audit'])
            for key in ('sg','p','t'):
                out[f'{key}{i}'] = a[key]
    out['audit'] = np.stack(audit)
    for name in ('local','prefix','variants','precision','inversion','release'):
        with np.load(CACHE/f'{name}.npz') as a:
            assert not set(out).intersection(a.files)
            out.update(a)
    for name in ('rep_local','rep_precision'):
        with np.load(CACHE/f'{name}.npz') as a:
            out.update({'rep_'+k:v for k,v in a.items()})
    path = HERE/'evidence.npz'
    if path.exists():
        with np.load(path) as old:
            assert set(out) == set(old.files)
            for k in out:
                assert np.array_equal(old[k],out[k]), k
        print('All measured arrays reproduced exactly')
    else:
        np.savez_compressed(path,**out)


def norm(x):
    return np.linalg.norm(x.astype(float),axis=-1)


def rel(a,b):
    return norm(a.astype(float)-b)/norm(b)


def trajectory(z,i):
    return dict(zip(z[f't{i}'],z[f'sg{i}'])),dict(zip(z[f't{i}'],z[f'p{i}']))


def manual_bptt(w,x,y,masks):
    """Unrolled NumPy chain rule. Derivative masks may differ from the FP64 forward pass."""
    a,r,o = w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16)
    h = [np.zeros((len(x),16))]
    for col in x.T:
        h.append(np.maximum(h[-1]@r.T + col[:,None]*a,0))
    z = h[-1]@o.T
    dz = np.exp(z-z.max(axis=1,keepdims=True))
    dz /= dz.sum(axis=1,keepdims=True)
    dz[np.arange(len(y)),y] -= 1
    dz /= len(x)
    go = dz.T@h[-1]
    results = []
    for obs in masks:
        ga,gr = np.zeros_like(a),np.zeros_like(r)
        dh = dz@o
        for j in reversed(range(10)):
            v = dh*obs[:,j]
            ga += v.T@x[:,j]
            gr += v.T@h[j]
            dh = v@r
        results.append(np.r_[ga,gr.ravel(),go.ravel()])
    return np.stack(results)


def local(z):
    ages = z['ages']
    raw = z['local_raw'].astype(float)
    m = dict(zip(z['keys'],z['local'].reshape(len(raw),-1).T))
    assert np.all(np.isfinite(z['local']))
    eps = np.finfo('f').eps
    actual = raw[:,10]-raw[:,7]
    linear = .001*(raw[:,4]**2-raw[:,3]**2)
    scale = np.maximum(raw[:,10].max(1),raw[:,7].max(1))
    residual = np.max(abs(actual-linear),axis=1)/(scale*eps)
    assert np.allclose(residual,m['eps_residual'],rtol=1e-6,atol=1e-8)
    assert np.allclose(rel(raw[:,4],raw[:,3]),m['rg'])
    assert np.allclose(rel(raw[:,10],raw[:,7]),m['rv'])
    assert np.array_equal(np.abs(actual).max(1),m['dv'])
    print('\nP1 | shared-state paired steps, 8 seeds per age, zero-based ages')
    print('age flips max|Δg|relative max|Δv| max relative v max v scale abs-v failures')
    n = len(z['local_seeds'])
    for k,t in enumerate(ages):
        q = slice(k*n,(k+1)*n)
        print(t,int(m['flips'][q].sum()),*(f'{m[key][q].max():.7g}' for key in ('rg','dv','rv','scale')),
              int(np.sum(m['dv'][q]>=2e-6)))
    print('maxima', ' '.join(f'{k}={m[k].max():.7g}' for k in
          ('dw','dm','dv','dce','rg','rv','same_w','same_m','same_v','eps_residual')))
    print('max errors vs independent double Adam (same gradient) abs W, rel m,v',
          *(f'{m[k].max():.7g}' for k in ('ideal_w','ideal_m','ideal_v')))
    same = m['flips']==0
    print('native masks identical',int(same.sum()),'/',len(same),'relative g median/max, relative v max',
          np.median(m['rg'][same]),max(m['rg'][same]),max(m['rv'][same]))
    print('FP64 masks differing from S,G total',int(m['sm64'].sum()),int(m['gm64'].sum()),
          'FP64 grad errors max with own S,G masks and native FP64 masks, copied G vs S max',
          *(f'{m[k].max():.7g}' for k in ('s64_rg','g64_rg','stock64','group64','copied_rg')))
    layers = [slice(None,16),slice(16,272),slice(272,None)]
    print('relative gradient error max by input recurrent readout, matched masks',
          [float(np.max(rel(raw[same,4,k],raw[same,3,k]))) for k in layers])
    if (~same).any():
        print('shared-W mask disagreements, seed age flips rel g original/copied and |Δv|')
        for i in np.flatnonzero(~same):
            print(z['local_seeds'][i%n],ages[i//n],int(m['flips'][i]),m['rg'][i],
                  m['copied_rg'][i],m['dv'][i])
    print('threshold |Δv|>=2e-6',np.sum(m['dv']>=2e-6),'/',len(same))
    worst = np.argmax(m['dv'])
    print('largest |Δv| seed t coord, stock v, gS, gG, actual Δv, .001*(gG²-gS²), residual/eps_scale',
          z['local_seeds'][worst%n],ages[worst//n],int(m['index'][worst]),
          *(f'{m[k][worst]:.12g}' for k in ('v_at','g_at','gg_at','delta_at','pred_at','eps_residual')))
    print('step+1 sham, min changed x and labels, changes to W from bias clock alone or rate alone (# pairs and max)',
          int(min(m['next_x'])),int(min(m['next_y'])),
          *[(int(np.count_nonzero(m[k])),float(max(m[k]))) for k in ('next_bias','next_lr')])
    print('direct stock one-ULP outward data edit, fixed y, changed true labels, mask flips, median/max rel g, max |Δv|, # >=2e-6',
          int(sum(m['edit_labels'])),int(sum(m['edit_flips'])),np.median(m['edit_rg']),max(m['edit_rg']),
          max(m['edit_dv']),sum(m['edit_dv']>=2e-6))
    masks = np.unpackbits(z['masks'],axis=-1)
    independent = np.stack([manual_bptt(raw[i*n,0],x.astype(float),y,ms)
                            for i,(x,y,ms) in enumerate(zip(z['inputs'],z['labels'],masks))])
    print('NumPy explicit BPTT vs FP64 autograd at both observed masks, first seed all ages max rel',
          rel(independent,z['grads']).max())
    assert rel(independent,z['grads']).max()<1e-9
    p1 = (max(m['same_w'])<2e-6 and max(m['same_m'])==max(m['same_v'])==0
          and np.median(m['rg'][same])<1e-4 and max(m['rg'][same])<.03 and max(m['rv'][same])<1e-4
          and max(residual)<=4)
    print('P1 numerical gates',bool(p1),'excluding bitwise signed-zero claim')


def masks(z,bs):
    d = z['prefix']
    f = d[:,:,0]>0
    print('\nP2 | first 256 unbroken updates, gradients before update')
    print('first nonzero mismatch update (1-based, -1 absent), by seed order')
    for label,idx in [('g',1),('W',7),('m',8),('v',9),('mask',0)]:
        x = d[:,:,idx]>0
        print(label,np.where(x.any(1),1+x.argmax(1),-1))
    print('first W difference ordered substitutions: m,v history, gradient, optimizer. Nonzero starts and squared norms')
    print(np.sum(d[:,:,14:17].sum(1)>0,axis=0),d[:,:,14:17].sum((0,1)))
    print('through 64 max |W m v| and CE',np.max(d[:,:64,[7,8,9,6]],axis=(0,1)))
    delta = d[f].sum(0)
    print('flips, changed batches, all batches, starts', int(delta[0]),int(f.sum()),f.size,int(f.any(1).sum()))
    if f.any():
        print('of changed sites, mismatching even with common S weights or common G weights',
              int(delta[12]),int(delta[13]))
        print('sums of squared gradient discrepancy original, mask-copy, jump, residual vs independent FP64 jump',
              delta[1:5])
        per = (d[:,:,1:3]*f[:,:,None]).sum(1)
        ratios = per[bs].sum(1)
        ratios = ratios[ratios[:,0]>0]
        print('copied/original on changed batches',delta[2]/delta[1],
              np.quantile(ratios[:,1]/ratios[:,0],[.025,.975]),'P2 mask gate',delta[2]<.5*delta[1])
        print('relative L2 jump reconstruction residual',np.sqrt(delta[4]/delta[3]))
    print('all steps pooled gradient energy, unchanged-mask share',d[:,:,1].sum(),d[~f,1].sum()/d[:,:,1].sum())
    e = d[:,-1,10:12]
    print('exploratory repeated mask locking through 256, sum W distance² original locked ratio',
          *e.sum(0),e[:,1].sum()/e[:,0].sum())


def evaluate(w,x,y):
    a,r,o = w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16)
    h = np.maximum(x[:,:1]*a,0)
    for col in x.T[1:]:
        h = h@r.T + col[:,None]*a
        np.maximum(h,0,out=h)
    z = h@o.T
    pred = z.argmax(1)
    z -= z.max(1,keepdims=True)
    ce = np.log(np.exp(z).sum(1))-z[np.arange(len(y)),y]
    return pred,(pred==y).mean(),ce.mean()


def paired(z,bs):
    labels = ['S','G','P','F','C','E','G@S','G@P','G@W','G@m','G@v','C0','G10']
    distances = []
    release = z["release"]
    after = []
    paired, independent = [], []
    effects = {}
    dose,cos = [],[]
    variants = [z['f'],z['c'],z['explicit'],*z['siblings'][[0,2,3,4,5]],z['c0'][-1],z['g10'][-1]]
    for i,s in enumerate(z['seeds']):
        sg,p = trajectory(z,i)
        x = np.random.default_rng(5554000+i).standard_normal((N_TEST,10))
        y = np.argsort(x,axis=-1)[:,-2]
        ds = sg[64][1].astype(float)-sg[64][0]
        dp = p[64].astype(float)-sg[64][0]
        dose.append(norm(dp)/norm(ds))
        cos.append((ds*dp).sum(1)/(norm(ds)*norm(dp)))
        for t,(stock,group) in sg.items():
            if t not in [64,256,1024,4096,8192,BASE,32768,65536,131072,262144,524288,786432,END]:
                continue
            rows = [stock,group]
            if t in p:
                rows.append(p[t])
            if t==BASE:
                rows += [v[i] for v in variants]
            wins,acc,ce = map(np.stack,zip(*(evaluate(w[0].astype(float),x,y) for w in rows)))
            dg,da,dc = np.mean(wins[1]!=wins[0]),acc[1]-acc[0],ce[1]-ce[0]
            dpert = (wins[2]!=wins[0]).mean() if t in p else np.nan
            rw,rm,rv = rel(group,stock)
            effects.setdefault(t,[]).append([rw,rm,rv,dg,dpert,da,dc])
            if t==BASE:
                distances.append((wins[:,None]!=wins[None,:]).mean(2))
                paired.append(np.stack([acc-acc[0],ce-ce[0]]))
                start,ordinary,shadow = release[-1,:,i]
                assert np.array_equal(ordinary,group[0])
                ref,alt = (evaluate(w.astype(float),x,y)[0] for w in (start,shadow))
                after.append([(ref!=wins[1]).mean(),(ref!=alt).mean()])
                other = trajectory(z,(i+1)%len(z["seeds"]))[0][BASE][0,0]
                other_wins = evaluate(other.astype(float),x,y)[0]
                independent.append(np.mean(other_wins!=wins[0]))
    print('\nP2/P3 | relative L2 state errors and paired winner diagnostics (private data only)')
    print('seed order at t=16384, rel W m v, D(S,G), D(S,P), acc G-S, CE G-S')
    print(np.column_stack([np.arange(len(z['seeds'])),effects[BASE]]))
    print('age n med rel W m v, mean D(S,G) D(S,P) acc G-S CE G-S')
    for t in sorted(effects):
        a = np.stack(effects[t])
        summary = np.r_[np.median(a[:,:3],axis=0),a[:,3:].mean(0)]
        print(t,len(a),*(f'{q:.8g}' if np.isfinite(q) else '--' for q in summary))
    print('P/S perturbation dose vs G/S at 64 (min,max) W,m,v and mean cos',
          np.min(dose,axis=0),np.max(dose,axis=0),np.mean(cos,axis=0))
    a = np.array(effects[BASE])
    r64 = np.array(effects[64])[:,0]
    w = np.median(a[:,0])
    ratio = w/np.median(r64)
    print('P2 W at warmup vs 64, ratio, median per-seed ratio, gate',
          w,np.median(r64),ratio,np.median(a[:,0]/r64),bool(w>1e-4 and ratio>100))
    print('paired 95% seed percentile intervals, n=16 (conditional on this diagnostic), 20000 draws')
    dg,dp,da,dc = a[:,3:].T
    for label,v in [('Dsg',dg),('Dsp',dp),('Dsg-Dsp',dg-dp),('Dsg-2Dsp-.005',dg-2*dp-.005),
                    ('acc G-S',da),('|acc G-S|',abs(da)),('CE G-S',dc)]:
        print(label,v.mean(),np.quantile(v[bs].mean(1),[.025,.975]))
    print('P3 point gates pooled winner disparity and signed accuracy bias',
          bool(dg.mean()<=2*dp.mean()+.005),bool(abs(da.mean())<.02))
    print('release after 256. W displacement squared vs same G continuation from stock state, summed over seeds')
    sq = np.square(release[:,1:].astype(float)-release[:,:1]).sum(axis=(2,3))
    print('age ordinary mask-locked ratio')
    print(np.column_stack([z['release_ages'],sq,sq[:,1]/sq[:,0]]))
    free,locked = np.array(after).T
    delta = locked-free
    print('D to same baseline at warmup, ordinary locked, locked-ordinary and 95% paired interval',
          np.mean(after,axis=0),delta.mean(),np.quantile(delta[bs].mean(1),[.025,.975]))
    print('descriptive D between stock and next independently seeded stock (cyclic), mean',
          np.mean(independent))
    print('exploratory warmup mean pairwise D, order',' '.join(labels))
    d = np.mean(distances,axis=0)
    print(d)
    print('acc-minus-stock, CE-minus-stock',np.mean(paired,axis=0))
    print('switch gradient at fixed optimizer S:F C:G, switch optimizer at fixed gradient S:C F:G',
          d[0,3],d[4,1],d[0,4],d[3,1])
    print('at identical G continuation from 64, compare S state with G, P, W-only, m-only, v-only',
          d[6,[1,7,8,9,10]])
    print('warmup under same optimizer, D(C,G), D(C,G10), D(C0,G), D(C,C0), D(G,G10)',
          d[4,1],d[4,12],d[11,1],d[4,11],d[1,12])
    panel = np.stack(distances)
    for i,j in [(4,12),(11,1)]:
        diff = panel[:,i,j]-panel[:,4,1]
        print('delta D for',labels[i],labels[j],'vs C-G, mean, paired interval, # reductions',
              diff.mean(),np.quantile(diff[bs].mean(1),[.025,.975]),np.sum(diff<0))


def diagnose(z):
    local(z)
    from rounding import from_proof
    from_proof(z)
    m,err,dv = z['modes'],z['round_errors'],z['v_err']
    print('extra local controls: stock, cuDNN no TF32, no cuDNN')
    print('median rel g errors vs FP64 by age, plus grouped in last column')
    print(np.median(m[:,:,[0,4,8,12]],axis=1))
    print('max abs v gap vs grouped and count >=2e-6',dv.max(0),np.sum(dv>=2e-6,axis=0))
    print('R contraction squared residuals vs stock (none, delta-only, h-only, both rounded)')
    print(np.sum(err**2,axis=(0,1))/np.sum(err[:,:,0]**2))
    raw = z['local_raw'].reshape(-1,len(z['local_seeds']),14,432)
    inv = z['inverted']
    assert np.array_equal(raw[:,:,4,:16],inv[:,:,0,:16])
    assert np.array_equal(raw[:,:,4,272:],inv[:,:,0,272:])
    dv10 = abs(inv[:,:,1]-raw[:,:,7]).max(-1)
    print('G10 vs stock |Δv| max, count >=2e-6',dv10.max(),np.count_nonzero(dv10>=2e-6))
    for i,j in np.argwhere(dv10>=2e-6):
        stock = raw[i,j,7]
        alt = inv[i,j,1]
        k = np.argmax(abs(stock-alt))
        print('G10 excursion: seed age coordinate v-stock v-G10 ULP difference rel-v',
              z['local_seeds'][j],z['ages'][i],k,stock[k],alt[k],
              alt.view('i')[k]-stock.view('i')[k],rel(alt,stock))
    print('median relative g difference to stock by age: G, G10')
    print(np.median(np.stack([rel(raw[:,:,4],raw[:,:,3]),m[:,:,13]],axis=2),axis=1))


def main():
    if 'pack' in sys.argv:
        pack()
    path = HERE/'evidence.npz'
    with np.load(path) as z:
        print('raw evidence SHA256',sha256(path.read_bytes()).hexdigest())
        seeds = z['seeds']
        n = len(seeds)
        bs = np.random.default_rng(5555000).integers(n,size=(BOOT,n))
        print('S,G,P seeds',seeds,'local',z['local_seeds'])
        print('trajectory lengths',np.array([z[f't{i}'][-1] for i in range(n)]))
        print('audited S,G batches, scalars',sum(z[f't{i}'][-1] for i in range(n)),
              sum(z[f't{i}'][-1] for i in range(n))*10240)
        print('x, label, clock errors, distinct signed zeros per trajectory\n',z['audit'])
        print('totals',z['audit'].sum(0),'group-size replay checks n=9, n=96',z['checks'],z['reverse'])
        assert not np.any(z['audit'][:,:3])
        diagnose(z)
        print('Exploratory replication on separate seeds',z['rep_local_seeds'])
        diagnose({k[4:]:z[k] for k in z.files if k.startswith('rep_')})
        masks(z,bs)
        ages = z['precision_ages']
        panel = [trajectory(z,i)[0] for i in range(n)]
        ref = np.array([[sg[t][1] for sg in panel] for t in ages])
        assert np.array_equal(z['c_history'][-1],z['c'])
        from rounding import describe
        describe(ages,z['c_history'],z['c0'],ref,z['g10'])
        paired(z,bs)


if __name__=='__main__':
    main()
