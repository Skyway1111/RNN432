"""Regenerate the numerical report directly from exact learner-level counts."""
import numpy as np
import endpoints
import grade
import retime
import redirect
from pack import *
from cross import CROSS,CHECKS,WAYS
from score import METRICS
import second
import renew

def fmt(xs):
    return ' '.join(f'{x:+.4f}' for x in xs)

def ci(x,b):
    lo,hi = np.quantile(b@x,[.025,.975])
    return f'{x.mean():+.6f} [{lo:+.6f},{hi:+.6f}]'

def get(x,key):
    return x[...,METRICS.index(key)]

def at(x,key,arm,time,suite=ARMS,grid=GRID):
    return get(x,key)[:,grid.index(time),suite.index(arm)]

def gradeall(data):
    print('REGISTERED BOUNDS')
    print('Absolute probabilities. Each family has separate simultaneous intervals.')
    print('A repeat is a sensitivity check on the same learners, never additional starts.')
    for r in (0,1):
        main = {age:decode(data[prefix('main',age,r)],PRIMARY) for age in AGES}
        print('\n#2325 panel',r)
        endpoints.compare(endpoints.columns(main))
        print('\n#2351 panel',r)
        grade.report(decode(data[prefix('second',65536,r)]))
        print('\n#2375 panel',r)
        retime.report(decode(data[prefix('renew',0,r)]))
        print('\n#2385 panel',r)
        redirect.report(data['redirect_test'][:,r])

def main_tables(data,boot):
    print('\nEXPLORATORY CHECKS')
    print('From here intervals are pointwise 95% paired start bootstrap. Absolute probabilities unless pp.')
    for age in AGES:
        x = decode(data[prefix('main',age,0)],PRIMARY)
        first = x[:,0]
        fit = data[f'fit_{age}']
        live = data[prefix('work',age,0)]
        pressure = data[f'pressure_{age}']
        a = get(first,'Y')[:,0]
        print('\nAge',age,'onset, 192 starts. D,T,M,d,t,U,C,S,A,L are damage calibrated.')
        print('name  skipped capped fitHarm heldHarm gainY gainAcc medianNorm medianLogitRMS meanWork')
        for j,name in enumerate(ARMS[1:],1):
            if name in BASE:
                ok,lost,sk,cap,_ = fit[:,BASE.index(name)].T
                row = f'{int(sk.sum()):3d} {int(cap.sum()):3d} {lost.sum()/ok.sum():.5f}'
            else:
                row = '  -   -       -'
            print(f'{name:3s}',row,fmt([get(first,'q_loss')[:,j].sum()/a.sum(),(get(first,'Y')[:,j]-a).mean(),
                (get(first,'acc')[:,j]-get(first,'acc')[:,0]).mean(),np.median(data[f'norms_{age}'][:,j]),
                np.median(data[f'energy_{age}'][:,j]),live[:,j,0].mean()]))
        print('max calibration cross terms for isolated d,t',max(abs(pressure[:,1,4]).max(),abs(pressure[:,0,5]).max()))
        print('max post-projection coordinate discrepancy through 512',live[:,:,2].max())
        print('max equal-length mismatch',np.max(abs(data[f'norms_{age}'][:,11:15]-data[f'norms_{age}'][:,3:4])))
        print('N raw levels then arm-minus-N in pp, times',GRID)
        for key in ('Y','acc'):
            v = get(x,key).mean(0)
            for j,name in enumerate(ARMS):
                print(f'{key:3s} {name:3s}',fmt(100*(v[:,j]-(v[:,0] if j else 0))))
        print('Selected Y contrasts, pointwise. Starts with positive / negative difference.')
        for t in (0,8,128,512,2560):
            for name,ref in [('T','D'),('t','d'),('eT','eD'),('M','D'),('M','U'),('M','C'),('M','pM'),('d','M')]:
                v = at(x,'Y',name,t)-at(x,'Y',ref,t)
                print(f'{t:4d} {name:2s}-{ref:2s}',ci(v,boot),(v>0).sum(),(v<0).sum())
        if age!=65536:
            continue
        for r in (0,1):
            x = decode(data[prefix('main',age,r)],PRIMARY)
            print('Panel',r,'actual mistake destinations vs N at +128')
            keys = ('gain','loss','change','wrong','wrong_max','wrong_third','wrong_other',
                    'loss_max','loss_third','loss_other','toLast','fromLast')
            print('arm',' '.join(keys))
            for name in ('D','T','M','d','t','U','C','S','pM'):
                print(name,fmt([at(x,k,name,128).mean() for k in keys]))
            print('T-D +128 Y nonwins on panel, IDs = 5420000+i')
            diff = at(x,'Y','T',128)-at(x,'Y','D',128)
            print('worst and best',[(int(START+i),round(float(diff[i]),6)) for i in [np.argmin(diff),np.argmax(diff)]])
            print('arm time change vs N in pp for H I L then joint gain, loss, pair fix, outsider fix, last fix, rescue D>tol, rescue D<=tol in pp')
            print('followed by near-boundary dD, dT, dM in units of fixed sigma')
            for t in (0,8,128,512,2560):
                for arm in ('D','T','M','d','t','U','C'):
                    y = [at(x,k,arm,t)-at(x,k,'N',t) for k in ('H','I','L')]
                    y += [at(x,k,arm,t) for k in ('q_gain','q_loss','pair_fix','out_fix','last_fix','rescue_Dpos','rescue_Dneg')]
                    u = data[prefix('mainflt',age,r)][:,GRID.index(t),ARMS.index(arm),:3]
                    print(f'{arm:2s} {t:4d}',fmt(np.array(y).mean(1)*100),fmt(u.mean(0)))

def crosses(data):
    print('\nTransplants. N paired with its live counterpart. Mean Y change vs N in pp.')
    for age,r in CROSS_REP:
        x = decode(data[prefix('cross',age,r)])
        print('Age',age,'panel',r,'columns',CROSS[1:])
        for j,way in enumerate(WAYS):
            y = get(x[:,j],'Y').mean(0)
            for k,time in enumerate(CHECKS):
                print(f'{way:7s} {time:3d}',fmt(100*(y[k,1:]-y[k,:1])))

def feedback(data):
    for age,r in SECOND_REP:
        x = decode(data[prefix('second',age,r)])
        print('\nFeedback age',age,'panel',r,'times',second.TIMES)
        print('Treatment T-D Y in pp then raw M-N effects at +8 on Y, I, iid in pp')
        for k in second.METHODS:
            y = get(x,'Y').mean(0)
            td = y[:,second.LABELS.index(k+'T')]-y[:,second.LABELS.index(k+'D')]
            add = [grade.select(x,k,'M',8,m)-grade.select(x,'N','M',8,m) for m in ('Y','I','acc')]
            print(k,fmt(100*td),'|',fmt(100*np.array(add).mean(1)))
        diag = data[prefix('diag',age,r)]
        print('max matched displacement error, number of zero fallbacks',diag[...,0].max(),int(diag[...,1].sum()))
        print('Age-specific diagnostic. CE>10 counts, max CE, worst learner / arm.')
        ce = data[prefix('secondce',age,r)]
        for k,t in enumerate(second.TIMES):
            m = ce[:,k]
            i,j = np.unravel_index(m.argmax(),m.shape)
            print(t,(m>10).sum(),round(m[i,j],6),START+6000+i,second.LABELS[j])
        m = data[f'newfit_{age}'][:,:,:3]
        print('Gap and local scale D,T,M skips / caps',m[:,:,:,2:4].sum(0).astype(int).tolist())

def renewal(data,boot):
    print('\nRenewal. Mean choice and rival agreement W→A under A weighting, joint and B joint')
    print(fmt(data['prop_matches'].mean(0)))
    print('Overlap in normalized closeness weights W,A and B,A',fmt(data['prop_overlap'].mean(0)))
    print('5% calibration at W then A. Skips, caps')
    for k in ('first','second'):
        print(k,data['prop_'+k][:,:,2:4].sum(0).astype(int).tolist())
    for r in (0,1):
        x = decode(data[prefix('renew',0,r)])
        y = get(x,'Y')
        print('Panel',r,'mean Y change vs N in pp times',renew.TIMES)
        print('then onset H I L iid in pp, fraction prior Y lost and cosine to current edit')
        for i,name in enumerate(renew.LABELS[1:],1):
            def diff(m):
                z = get(x,m)[:,0]
                return (z[:,i]-z[:,0]).mean()
            corr = data['prop_cos'][:,renew.FACTORS.index(name[0]),renew.TASKS.index(name[-1])].mean()
            print(f'{name:3s}',fmt(100*(y[:,:,i]-y[:,:,0]).mean(0)),'|',fmt([100*diff(k) for k in ('H','I','L','acc')]),
                  round(get(x,'q_loss')[:,0,i].sum()/y[:,0,0].sum(),6),round(corr,6))
        for key in ('Y','acc'):
            for a,b in [('AT','WT'),('jT','WT'),('wT','WT'),('jT','AT'),('A5T','W5T'),('AM','WM')]:
                f = lambda k:at(x,key,k,0,renew.LABELS,renew.TIMES)
                z = f(a)-f(b)
                print(key,a,b,ci(z,boot),(z>0).sum(),(z<0).sum())
        z = y[:,0,renew.LABELS.index('AT')]-y[:,0,renew.LABELS.index('WT')]
        print('nonpositive live minus stale',[(int(i+START+7000),round(float(z[i]),6)) for i in np.flatnonzero(z<=0)])

def transfer(data,boot):
    print('\nTransfer. W 5% dose, mean retained lengths checked after FP32 rounding.')
    stats = data['redirect_diagnostic']
    print('max absolute length spread across non-N arms',np.ptp(stats[:,1:,-1],axis=1).max())
    print('W total skips / caps',data['redirect_fit'][:,0,2:4].sum(0).astype(int))
    for r in (0,1):
        x = data['redirect_test'][:,r]
        print('Panel',r,'N absolute levels and changes in pp Y acc H I L, then harm/priorY and diagnostic agreement')
        print('Columns',redirect.SCORES)
        for i,name in enumerate(redirect.METHODS):
            v = x[:,i,:5]-(x[:,0,:5] if i else 0)
            print(f'{name:10s}',fmt(100*v.mean(0)),round(x[:,i,5].sum()/x[:,0,0].sum(),6),fmt(stats[:,i].mean(0)))
        for k in ('Y','acc'):
            z = x[:,:,redirect.FIELDS.index(k)]
            for a,b in [('ridge','N'),('J','N'),('cell','stale'),('rival','stale'),('earlier','last'),
                        ('hidden','head'),('ridge256','ridge'),('ridge','stale')]:
                d = z[:,redirect.METHODS.index(a)]-z[:,redirect.METHODS.index(b)]
                print(k,a,b,ci(d,boot),(d>0).sum(),(d<0).sum())
            if k=='Y':
                num = z[:,redirect.METHODS.index('ridge')]-z[:,1]
                den = z[:,redirect.METHODS.index('J')]-z[:,1]
                ratios = (boot@num)/(boot@den)
                print('recovery mean ratio and pointwise interval',num.mean()/den.mean(),np.quantile(ratios,[.025,.975]))
                j = num.argmin()
                print('worst ridge vs stale',START+300+j,num[j])

if __name__=='__main__':
    data = read(HERE/'counts.npz')
    gradeall(data)
    boot = endpoints.resampling()
    main_tables(data,boot)
    crosses(data)
    feedback(data)
    renewal(data,boot)
    transfer(data,boot)
