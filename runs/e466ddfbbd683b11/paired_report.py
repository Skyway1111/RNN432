"""Independent validation of the transfer of credit, changes of order, and recipe choices."""
import sys
import numpy as np

from engine import CACHE
from paired import ARMS,FIELDS,SIZES,FIRST
from study import load,digest
from report import Boot,line,raw,div

def design(a,d):
    q=str(d)+'_'
    return {k[len(q):]:v for k,v in a.items() if k.startswith(q)}


def pick(x,idx):
    return x[np.arange(len(x)),idx]


def lt(b,title,z):
    v=b.mean(z)
    lo,hi=np.quantile(v[1:],[.025,.975])
    print(f'{title:56s} {v[0]: .7f} [{lo: .7f},{hi: .7f}] < 0 '+('PASS' if hi<0 else 'MISS'))


def rank(tag,x,b):
    # Re-select the best fixed arm inside the bootstrap to include its optimism.
    s,j=FIELDS.index('S'),FIELDS.index('S16')
    forecast,idx,observed,later=x['predscore'],x['choose'],x['observed'].mean(1),x['future']
    util=forecast[:,:, [s,j,1,4,5]]*[1,1,1,-1,1]
    np.testing.assert_array_equal(idx,1+util[:,1:].argmax(1))
    print(tag,'Candidate order',*ARMS)
    for k,name in enumerate(('S','S16','acc','negative CE','T')):
        choice=idx[:,k]
        print(name,'selections',np.bincount(choice,minlength=len(ARMS)).tolist())
        if k<2:
            same=util[:,1:,k]==util[:,1:,k].max(1,keepdims=True)
            print('ties for maximum forecast, all tied, all zero',
                  (same.sum(1)>1).sum(),same.all(1).sum(),(util[:,1:,k]==0).all(1).sum())
            more=(same*observed[:,1:,(s,j)[k]]).sum(1)/same.sum(1)
            b.report(name+' uniform tiebreak minus plain',more-observed[:,0,(s,j)[k]])
        test=pick(observed,choice)
        raw(tag+' '+name+' observed means',test.mean(0))
        raw(tag+' '+name+' predicted means',pick(forecast,choice).mean(0))
        for metric in ('S','S16','acc'):
            u=FIELDS.index(metric)
            gain=test[:,u]-observed[:,0,u]
            b.report(name+' choice vs plain '+metric,gain)
            if k in (0,1):
                b.report(name+' choice vs edit average '+metric,test[:,u]-observed[:,1:,u].mean(1))
                b.report(name+' after release vs plain '+metric,pick(later,choice)[:,u]-later[:,0,u])
                for k2 in (2,3,4):
                    b.report(name+' choice vs '+('acc','CE','T')[k2-2]+' selection '+metric,
                             test[:,u]-pick(observed,idx[:,k2])[:,u])
                best=b.w@observed[:,:,u]/b.n
                h=np.argmax(best[0])
                threshold=(.01 if k==0 else .001) if metric==name else None
                line(name+' choice vs best fixed ('+ARMS[h]+') '+metric,
                     b.mean(test[:,u])-best.max(1),threshold)
    b.report('S vs S16 different interventions',(idx[:,0]!=idx[:,1]).astype(float))
    for name in ('S','S16','acc','T','demand','S_low','S_high','acc_low','acc_high'):
        u=FIELDS.index(name)
        b.report('S16 vs S selection '+name,pick(observed,idx[:,1])[:,u]-pick(observed,idx[:,0])[:,u])
    print('Decision quality vs prediction scale and terminal outcome.')
    for u in (s,j,1):
        label=FIELDS[u]
        estimated=forecast[:,:,u]
        truth=observed[:,:,u]
        b.report(label+' baseline forecast MAE',abs(estimated[:,0]-truth[:,0]))
        b.report(label+' intervention MAE',abs(estimated[:,1:]-truth[:,1:]).mean(1))
        diff=truth[:,1:]-truth[:,0,None]
        pdiff=estimated[:,1:]-estimated[:,0,None]
        b.report(label+' edit-vs-plain sign agreement, half ties',(.5+.5*np.sign(diff*pdiff)).mean(1))
        line(label+' edit-vs-plain MSE gain vs zero',
             1-div(b.mean(((pdiff-diff)**2).mean(1)),b.mean((diff**2).mean(1))))
    print('Per seed: id chosen S and S16 arms; S S16 accuracy on plain, S choice, S16 choice.')
    for i in range(len(idx)):
        raw(f'{FIRST+i} {ARMS[idx[i,0]]} {ARMS[idx[i,1]]}',
            observed[i,[0,idx[i,0],idx[i,1]]][:,[s,j,1]])


def endpoints(d,x):
    n=SIZES[d]
    b=Boot(n,1791015+(d==16))
    print('\nIndependent P cohort',d,n,'primary' if d==12 else 'transfer')
    f=x['predscore']
    both=x['observed']
    z=both.mean(1)
    a={k:i for i,k in enumerate(ARMS)}
    def cmp(hi,lo,metric,data=z):
        u=FIELDS.index(metric)
        return data[:,a[hi],u]-data[:,a[lo],u]
    def effect(k,metric,data=z):
        return cmp(k+'+',k+'-',metric,data)
    print('Crossing-stratum replication thresholds, pointwise.')
    b.report('H+ minus H− S',effect('H','S'),0.)
    lt(b,'H+ minus H− low minus high',effect('H','S_low')-effect('H','S_high'))
    lt(b,'H+ minus H− crossing S16',effect('H','S16'))
    b.report('B+ minus B− T low minus high',effect('B','T_low')-effect('B','T_high'),.025)
    b.report('B+ minus B− S low minus high',effect('B','S_low')-effect('B','S_high'),.02)
    b.report('M+ vs X+ S16',cmp('M+','X+','S16'),.002)
    b.report('M+ vs plain S16',cmp('M+','plain','S16'),.005)
    print('All fields; low and high denote the two members of the same crossing pair.')
    print(*FIELDS)
    for arm in ARMS:
        raw(arm,z[:,a[arm]].mean(0))
    raw('max dose, squared increment error, fallbacks, max local CE and T cosines (except H)',
        [*x['log'][:,:,:2].max((0,1)),x['log'][:,:,2].sum(),*x['log'][:,2:,3:5].max((0,1))])
    for tag in 'HBDMX':
        for metric in ('S','S16','S_low','S_high','S_lowS_high','last','nonlast','acc','acc_low','acc_high',
                       'acc_last','acc_nonlast','T','T_low','T_high','D_low','D_high'):
            u=effect(tag,metric) if metric!='S_lowS_high' else effect(tag,'S_low')-effect(tag,'S_high')
            b.report(tag+' +/- '+metric,u)
        for label in ('S','S16','acc'):
            fmt=label+' effect pred, actual, panel0, panel1, later'
            raw(tag+' '+fmt,[effect(tag,label,v).mean() for v in (f,z,both[:,0],both[:,1],x['future'])])
    for h,l in [('M+','plain'),('M+','U+'),('M+','X+'),('M+','D+'),('M+','C+'),('M+','A+'),
                ('C+','A+'),('D+','H+'),('B+','plain')]:
        for metric in ('S16','S','acc','CE'):
            b.report(h+' vs '+l+' '+metric,cmp(h,l,metric))
    rank('d'+str(d),x,b)


if __name__=='__main__':
    if '--demo' in sys.argv:
        import report
        report.NP=128
        with np.load(CACHE/'pairpilot.npz') as a:
            rows={k:np.repeat(v[None],SIZES[int(k.split('_')[0])],axis=0) for k,v in a.items()}
    else:
        rows={}
        for k in ('predict','test'):
            data=load(k)
            print(k,digest(data))
            rows.update(data)
    for d in SIZES:
        endpoints(d,design(rows,d))

