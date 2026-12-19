"""Out-of-sample edits, uncertainty, sensitivity and frozen forecast evaluation."""
from hashlib import sha256
import sys
import numpy as np

from forecast import SCALES,calibration,panels,predictions
from grids import tables
from intervene import choices,forecast_scores,quartets,reversal,scaled,specificity,strict
from model import CACHE,END,NAMES,STOPS,forward,lookup,norm2,weights
from products import estimate,fmt


def avg(rows):
    return {k:np.mean([r[k] for r in rows],axis=0) for k in rows[0]}


def effects(w,n,t,name,x,qs,pars,digests):
    final = t==END
    tabs = tables(n,name,t,final)
    tab = tabs['G']
    f = forward(w,x)
    u,g = lookup(tab,x)
    rank = (-x).argsort(1)
    z = choices(f,g,rank)
    z.update(specificity(x,f,g,u,rank,tab,w))
    z['frozenMargin'] = np.sort(f,axis=1)[:,-1]-np.sort(f,axis=1)[:,-2]
    z['rankGap'] = np.min(-np.diff(np.take_along_axis(x,rank[:,:3],1),axis=1),axis=1)
    z['relEnergy'] = norm2(f-g)/norm2(f).mean()
    z['topSmall'] = x.max(1)<1.
    out = {'iid':z}
    if n==10 and name in NAMES[2:]:
        rms = calibration(w)
        h = sha256()
        for c in SCALES:
            if c==1.:
                a,b = u,g
            else:
                a,b = lookup(tab,x*c)
            order,delta,preds = predictions(x*c,f/rms*c,t,pars)
            for v in [delta,*preds.values()]:
                h.update(v.tobytes())
            scores = forecast_scores(f/rms*c,b/rms,order,delta,preds)
            out[f'p{c}'] = scores
            out[f's{c}'] = scaled(f,b/c,a/c,f-g,rank,tuple(v/c for v in tab))
        assert h.hexdigest()==str(digests[f'{name}_{t}'])
        out['pooled'] = avg([out[f'p{c}'] for c in SCALES])
    for key,table in tabs.items():
        for k,(xx,target,mass) in qs.items():
            if key!='G' and k not in (7,2):
                continue
            h = xx.reshape(-1,n)
            r = forward(w,h)
            p,q = lookup(table,h)
            v = reversal(r,q,target)
            if key=='G':
                v['P1'] = strict(p.reshape(*target.shape,n),target)[0].all(0)
            out[f'R{k}_{key}'] = v
        if key!='G':
            b = lookup(table,x)[1]
            s = choices(f,b,rank,False)
            s['disagree'] = b.argmax(1)!=g.argmax(1)
            s['relError'] = norm2(b-g)/norm2(f).mean()
            out[key] = s
    return {key:{k:np.asarray(a,dtype=float) for k,a in z.items()} for key,z in out.items()}


def paired(d,w=1):
    m,se = estimate(d*w,w)
    return f'{m:.6f} [{m-1.96*se:.6f},{m+1.96*se:.6f}]'


def show(z,keys,w=1):
    return ' '.join(k+'='+fmt(z[k]*w,w) for k in keys.split())


def display(n,t,name,out,qs):
    z = out['iid']
    print('iid',n,t,name,len(z['f']),show(z,'f g rot opposite half flip rotflip relEnergy'),
          'loss',fmt(z['f']-z['g']),'excess',fmt(z['rot']-z['g']),'max',fmt(z['max']),
          'toMax/grossLoss',fmt(z['toMax'],z['lost']) if z['lost'].sum() else '-')
    print('  controls',show(z,'P1 pull2 removeBias noBias noOrigin rankCut rankRestore donorCut '
                           'donorRestore oracle lost gained toThird Cf Cg Cr Copp'),
          'tieF tieG zeroDonor',*(z[k].sum() for k in ('tieF','tieG','zeroDonor')))
    if t==END and name!='HELD':
        high = z['frozenMargin']>=np.median(z['frozenMargin'])
        wide = z['rankGap']>=np.median(z['rankGap'])
        for mask,tag in ((high,'highMargin'),(wide,'wideGap'),(high&wide,'both'),(z['topSmall']>0,'M<1')):
            print('  stratum',tag,mask.sum(),show(z,'f g rot max',mask),
                  'rotation minus G',fmt(mask*(z['rot']-z['g']),mask))
    for k,(_,_,mass) in qs.items():
        r = out[f'R{k}_G']
        print('  strict',k,len(mass),show(r,'F G rot ind opp half P1 Fp Gp rotp indp FH FL GH GL',mass),
              'loss',fmt(mass*(r['F']-r['G']),mass),'excess',fmt(mass*(r['rot']-r['G']),mass))
    for variant in ('halfgrid','scr0','scr1','coarse'):
        if variant not in out:
            continue
        s = out[variant]
        k = 7 if n==10 else 2
        r = out[f'R{k}_{variant}']
        m = qs[k][2]
        print('  sensitivity',variant,show(s,'disagree relError g rot'),
              'strict',show(r,'G rot',m))
    if 'pooled' in out:
        for c in (*SCALES,'pooled'):
            p = out['pooled' if c=='pooled' else f'p{c}']
            print('  forecast',c,show(p,'zero gap D rich richD fixed final edit dhat pair0 pairD pairRich '
                  'errFull0 errFull restoreD restoreNormD normNullD'))
            if c!='pooled':
                print('  scale',c,show(out[f's{c}'],'G GM U UM offset offsetM origin originM norm normM'))
    sys.stdout.flush()


def joint(sets):
    return {k:avg([s[k] for s in sets]) for k in sets[0]}


def review(final,history,qs):
    z = final['iid']
    r = final['R7_G']
    m = qs[7][2]
    print('HELD-OUT H1 H2 means with paired 95% intervals, networks s2/s3/s4/example')
    for j,d,base,w,limit in [('H1',z,'f',1,.15),('H2',r,'F',m,.20)]:
        key = 'g' if j=='H1' else 'G'
        for k,threshold in ((base,limit),('rot',.025 if j=='H1' else .04)):
            a = d[k]-d[key]
            mean,se = estimate(a*w,w)
            print(j,k,'minus projected',paired(a,w),'lower >',threshold,mean-1.96*se>threshold)
            print('  by panel',*(paired(y,q) for y,q in zip(np.split(a,2),np.split(np.broadcast_to(w,a.shape),2))))
    for variant in ('halfgrid','scr0','scr1'):
        s = final[variant]
        a = final['R7_'+variant]
        print('sensitivity',variant,'H1',paired(s['f']-s['g']),paired(s['rot']-s['g']),
              'H2',paired(a['F']-a['G'],m),paired(a['rot']-a['G'],m))
    print('H3 late-4096 loss, three heldout seeds',paired(history['late']-history['early']))
    print('H3 s2 update 131072-65536 loss',paired(history[131072]-history[65536]))
    low,high = final['s0.6'],final['s1.4']
    for key in ('G','U','offset','origin','norm'):
        print('H3 low-high max and high-low acc',key,paired(low[key+'M']-high[key+'M']),paired(high[key]-low[key]))
    print('H4 top1 among correct to incorrect',fmt(z['toMax'],z['lost']))
    for c in ('p0.6','p1.0','p1.4','pooled'):
        p = final[c]
        print('H4',c,'relative MSE improvement D vs control (SE)',
              *(k+'='+fmt(p[k]-p['D'],p[k]) for k in ('zero','gap','rich','richD','fixed','final')),
              'richD vs rich',fmt(p['rich']-p['richD'],p['rich']))
    print('Time-specific D vs pooled time-blind D and fixed final, all stops excluding example, paired')
    q = avg(history['forecast'])
    print('time',fmt(q['fixed']-q['D'],q['fixed']),fmt(q['final']-q['D'],q['final']))


def run(n):
    history = {'forecast':[]}
    pars,digests = [dict(np.load(CACHE/name)) for name in ('fit.npz','digests.npz')]
    print('Conditional mean(SE). Natural iid PCG 966200+n, 966300+n. Reversals 966400+k, 966500+k.')
    print('Strict full four, suffix H/L individually. p = old pair strict. P1 <=1. rot common. ind independent.')
    print('Forecast zero gap D rich richD fixed final are MSE. Pair and full are disagreement rates.')
    for t in STOPS:
        count = 32768 if t==END else 16384
        x = panels(n,count)
        qs = {k:quartets(n,k,count//4) for k in ((7,9) if n==10 else (2,))}
        if t in (0,END):
            for k,(_,_,mass) in qs.items():
                print('mass',n,k,len(mass),fmt(mass))
        keep = []
        for name in NAMES if n==10 and t==END else NAMES[:5]:
            out = effects(weights(name,t,n),n,t,name,x,qs,pars,digests)
            display(n,t,name,out,qs)
            if n!=10 or name in NAMES[:2]:
                continue
            if name=='s2' and t in (65536,131072):
                z = out['iid']
                history[t] = z['f']-z['g']
            keep.append(out)
        if n==10:
            merged = joint(keep[:3])
            history['forecast'].append({k:merged['pooled'][k].reshape(2,-1)[:,:16384].ravel()
                                        for k in ('D','fixed','final')})
            if t==4096:
                history['early'] = merged['iid']['f']-merged['iid']['g']
            if t==END:
                # The early panels are the first half of each final panel.
                d = merged['iid']['f']-merged['iid']['g']
                history['late'] = d.reshape(2,-1)[:,:16384].ravel()
                held = joint(keep)
                display(n,t,'HELD',held,qs)
                review(held,history,qs)
    if n==10:
        print('All held-out forecast SHA256 digests matched.')


if __name__=='__main__':
    for n in map(int,sys.argv[1:]):
        run(n)
