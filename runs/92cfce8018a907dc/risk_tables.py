import summarize as summary
from summarize import rows, band, bootstrap, means, bybase, load
from risk import *


def key(row):
    return tuple(map(int,row[:3]))


def panel_of(x):
    a=np.full((6,J+1,3),np.nan)
    for k,v in x.items():
        a[k]=v
    assert np.isfinite(a[:,:J,1:]).all() and np.isfinite(a[:,J,0]).all()
    return a


def budget_table():
    truth=panel_of({key(row):float(row[3])/REFERENCE for row in rows('ref')})
    noise=truth*(1.-truth)/(REFERENCE-1)
    print('\nIndependent full-model reference. corrected MSE = mean shifted squared error minus iid reference variance')
    print('Mean accuracy by noise 0, .002, .004',means(truth),'reference variance',means(noise))
    forecasts={}
    for row in rows('full'):
        budget,method,n,charge=row[3:7]
        item=(int(budget),method)
        if item not in forecasts:
            forecasts[item]=[int(n),int(charge),{}]
        assert forecasts[item][:2]==[int(n),int(charge)]
        assert key(row) not in forecasts[item][2]
        forecasts[item][2][key(row)]=np.fromiter(map(float,row[7:]),float)
    estimates={}
    boot={}
    detail={}
    keep=['iid','sobol','sobol2','mass','switch','A_iid_cv','A_iid_unit','A_iid_m','A_sobol_cv','A_sobol_m',
          'R28_sobol_cv','curve_sobol_cv','blend_sobol_cv','blend_sobol_m']
    for B in BUDGETS:
        iid=noise*REFERENCE/(B//FWD)
        print(f'\nBudget {B} ideal iid risks 0, .002, .004',means(iid))
        print('Method  n contexts/trials, charge, MSE/iid clean .002 .004, signed bias .002 .004')
        qmean=means(iid)
        den=bootstrap(iid)
        for (b,tag),(n,c,p) in forecasts.items():
            if b!=B: continue
            err={k:v-truth[k] for k,v in p.items()}
            bias=panel_of({k:v.mean() for k,v in err.items()})
            mse=panel_of({k:(v*v).mean() for k,v in err.items()})-noise
            ratio=means(mse)/qmean
            print(f'{tag:22s} {n:5d} {c:8d}',*(f'{x:8.4f}' for x in ratio),*(f'{x:+.6f}' for x in means(bias)[1:]))
            if tag in keep:
                name=f'{B//100000} {tag}'
                estimates[name]=ratio[1:]
                boot[name]=bootstrap(mse)/den
                detail[tag]=bybase(mse)/bybase(iid)
        print('Per base empirical ratios of MSE to ideal iid')
        print('scale base     '+' '.join(f'{k:>13s}' for k in keep))
        for s in range(3):
            for i,t in enumerate(BASES):
                print(f'{SCALES[s]:.3f} {t:8s}',*(f'{detail[k][i,s]:13.4f}' for k in keep))
    band('Whole-model ratios, 18 and 72 denote 1.8M and 7.2M scalar work',estimates,boot)


def cond_table():
    data={}
    for row in rows('conditional'):
        k=(int(row[3]),row[4],int(row[5]))
        data.setdefault(k,{})[key(row)]=float(row[6])
    print('\nConditional randomized Sobol twin shifts')
    print('Ratio to same-budget iid, n is paid residual count. plain uses that n without control.')
    primary,names=load('moments')
    v=primary['within'][...,0]
    emp={}
    boot={}
    dboot=bootstrap(v)
    for (budget,tag,n),x in data.items():
        y=panel_of(x)
        name=f'{budget} {tag} n{n}'
        emp[name]=(means(y)/means(v)*budget)[1:]
        boot[name]=bootstrap(y)*budget/dboot
    band('Conditional MSE versus iid. Joint over all budgets and methods',emp,boot)
    print('\nAnalytic residual cost at iid conditional targets. Use c=.5 for A and .75 elsewhere.')
    print('work ratio tends to (1-r)*(2880+q)/2880 with many draws. critical n ignores integer rounding.')
    for name,tag in [('A','A'),('R28','R28_all'),('curve','curve'),('blend','blend')]:
        i=names.index(tag)
        B,q=COSTS[name]
        cc=SHRINK[name]
        power=means(2*cc*primary['cov'][...,i]-cc*cc*primary['hvar'][...,i])/means(v)
        for s in (1,2):
            r=power[s]
            limit=(1+q/FWD)*(1.-r)
            cut=(B/FWD)*(1-r)/(1.-limit) if limit<1. else np.inf
            print(f'{name:6s} {SCALES[s]:.3f} r={r:.5f} limit={limit:.5f} cut={cut:.1f} paid n={{',end=' ')
            for budget in COND:
                n=(budget*FWD-B)//(FWD+q)
                if n>0:
                    print(f'{budget}: {(1-r)*budget/n:.4f}',end=' ')
            print('}')


if __name__=='__main__':
    summary.ROOT=DIR/sys.argv[1]
    for task in sys.argv[2:]:
        globals()[task]()
