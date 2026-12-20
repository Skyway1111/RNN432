"""Secondary tests of coverage, protected fitting and unlabelled distillation."""
import numpy as np
from report import boot, estimates, load
from tails import ALPHAS, NAMES, TERMS


def report(groups):
    a = load('tails',groups)
    print('Exploratory',groups,'IDs',a['ids'][0],a['ids'][-1],len(a['ids']))
    q,i,j,g,*cov = a['measure'].T
    print('q iid second G totals',a['measure'].sum(0)[:4].astype(int))
    print('conditional coverage required vs actual',[(round((1-alpha)**2,6), round(c.sum()/q.sum(),6))
                                                     for alpha,c in zip(ALPHAS,cov)])
    print('fit95 dose counts',np.unique(a['choice'][:,0],return_counts=True),
          'unlabelled student choices',np.unique(a['step'],return_counts=True))
    metric = lambda arm,key: a['metrics'][:, NAMES.index(arm), TERMS.index(key)]
    ratio = lambda n,d: n.sum()/d.sum() if d.sum() else np.nan
    print('arm            Y         I         J       Dsame       Ghit       Gstay    Gmatched   Gcovered    gainY     lostY     norm      P MSE fraction')
    for arm in NAMES:
        m = lambda key: metric(arm,key)
        values = [ratio(m(k),n) for k,n in zip('YIJ',(q,i,j))]
        values += [ratio(m('fixed'),q)]
        values += [ratio(m(k),g) for k in ('Ghit','stayG','sameG','capG')]
        values += [ratio(m(k),q) for k in ('Ygain','Ylost')]
        values += [np.sqrt(m('pwr').mean()), ratio(m('error'),metric('W','error'))]
        print(f'{arm:10}', *(f'{v:10.6f}' for v in values))
    print('D violations on guaranteed cases',int(a['metrics'][...,TERMS.index('Dviol')].sum()))
    print('zero stayG on one-order models denotes no common-shift certificate. Zero Gcovered outside protected rules denotes no guarantee.')
    if groups!='AB':
        return
    rows = {}
    for arm, ref in [('clip99','U'),('clip95','U'),('clip81','U'),('fit95','U'),('fit95','locked'),
                     ('fit95','W'),('fit95','P'),('sym95','sham95'),('LS','W'),('LS_tied','W'),
                     ('distill','W'),('distill','single'),('distill','LS_tied'),('distill','tied')]:
        for k,n in zip('YIJ',(q,i,j)):
            rows[f'{arm}-{ref} {k}'] = metric(arm,k)-metric(ref,k),n
        if arm not in ('LS','LS_tied','distill'):
            rows[f'{arm}-{ref} Ghit'] = metric(arm,'Ghit')-metric(ref,'Ghit'),g
            rows[f'{arm}-{ref} certified G'] = metric(arm,'stayG')-metric(ref,'stayG'),g
    for arm in ('clip95','fit95','P','U','locked','distill','tied'):
        rows[arm+' gross G hit'] = metric(arm,'Ghit'),g
        if arm not in ('distill','tied'):
            rows[arm+' certified G'] = metric(arm,'stayG'),g
            rows[arm+' mixed discrepancy'] = q-metric(arm,'fixed'),q
    rows['distilled drive explained'] = metric('W','error')-metric('distill','error'),metric('W','error')
    print('pointwise 95% paired intervals over learners, 20000 stratified resamples')
    theta, dist = estimates(list(rows.values()),boot('AB',5509010))
    for k, val, (lo, hi) in zip(rows,theta,np.quantile(dist,[.025,.975],axis=0).T):
        print(f'{k:32} {val: .7f} [{lo: .7f}, {hi: .7f}]')


if __name__ == '__main__':
    import sys
    for group in sys.argv[1:] or ('A','B','C','AB'):
        report(group)
