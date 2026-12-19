"""Which update first lets the two teachers disagree?"""
import sys

import numpy as np

from acquire import AGES, ARMS, TEACHER
from cube import CACHE, CENSOR, contrast, logits, prefix, sector
from engine import event
from summary import RAW, cos, diff, hit, mask, metrics, report, table, verdict


def joint(truth, pred):
    t, k = event(truth)
    u, i = event(pred)
    return (u<CENSOR)&(t<CENSOR)&(k//4==i//4)&(abs(t-u)<=64)


def reached(ev,key):
    t, k = event(ev)
    return (t<=512)&(key//4==k//4)


def signed(pre, obs):
    x = (pre*obs>0)+.5*(pre*obs==0)
    return x.reshape(len(pre),-1).mean(1)


def first(lock, plain, edits):
    b = lock['B']
    w = lock['init']
    seeds = lock['seeds']
    blind, band, ext, _ = sector(w)
    assert np.array_equal(b,blind)
    silent = (contrast(w)==0).all(1)
    unbanded = ~band.any((1,2))
    print('A blind by formula',b.sum(),'silent',silent.sum(),'unbanded',unbanded.sum(),
          'silent xor B',seeds[silent!=b])
    RAW.update(seeds=seeds, B=b)
    report('P1-init',{'blind':b,'silent':silent,'unbanded':unbanded}, {'blind':('>',.04)})
    base = plain['Pev']
    assert np.array_equal(plain['Qev'],base)
    t,k=event(base)
    nb = np.bitwise_count(base[:,1].astype('u2'))
    valid = t<CENSOR
    trueforce = contrast(base[:,9:])[:,4:20]
    estimate = contrast(lock['common'][:,9:])[:,4:20]
    print('At exit multi bands', (nb>1).sum(), 'no bands', (valid&(nb==0)).sum(),
          'no R contrast', (valid&(trueforce==0).all(1)).sum(),
          'no total contrast', (valid&(contrast(base[:,9:])==0).all(1)).sum(),
          'censored', (~valid).sum(), 'quantiles', np.quantile(t,[.05,.5,.95]))
    print('exterior-only seeds',seeds[b][valid&(nb==0)])
    RAW.update(t=t.astype('i2'), first=k.astype('i1'), bands=base[:,1].astype('u2'))
    rates={f'by{age}':t<=age for age in (128,256,512,1024)}
    for key in ('reject','gap','uniform'):
        age, receiver = event(edits[key])
        rates[key+'512']=age<=512
        rates[key+'1024']=age<=1024
    report('P1-entry',rates,{'by1024':('>',.5)})
    scores={}
    for name in ('common','constant','coarse','reject','gap','uniform'):
        ev=lock[name]
        u,i=event(ev)
        RAW['forecast'+name]=np.column_stack((u,i)).astype('i2')
        scores[name]=joint(base,ev)[valid]
        print('forecast',name,'no-exit',int((u==CENSOR).sum()),'all-start receiver',
              np.mean((i//4==k//4)&valid),'site',np.mean((k==i)&valid),
              'abs time error incl censors',np.mean(abs(t-u)))
    scores['gain_vs_constant']=diff(scores['common'],scores['constant'])
    scores['reject_minus_gap']=diff(scores['reject'],scores['gap'])
    for name in ('raw','near'):
        scores[name+'Receiver']=(k//4==lock[name]//4)[valid]
    scores['edgeTop'] = ((abs(trueforce).argmax(1)==abs(estimate).argmax(1)) &
                         (abs(trueforce).max(1)>0) & (abs(estimate).max(1)>0))[valid]
    scores['cosR']=cos(trueforce,estimate)[valid]
    report('P1-forecast',scores,{'common':('>',.65),'gain_vs_constant':('>',.10),'reject':('>',.75),
                                 'reject_minus_gap':('>',.4)})
    # Initialization-only extrapolation, blockwise fork and true P−Q changes.
    pp,qq,nn = [plain[label+'256'] for label in TEACHER]
    pp0,qq0,nn0 = [lock['t'+label] for label in TEACHER]
    for label,a,q,a0,q0,sel in [('P-Q active',pp,qq,pp0,qq0,~b),('P-Q B',pp,qq,pp0,qq0,b),
                                 ('P-N',pp,nn,pp0,nn0,np.ones(len(w),bool))]:
        dr = (a-q)[sel,4:20]
        pred = (a0-q0)[sel,4:20]
        dq = (prefix(a)[2]-prefix(q)[2])[sel]
        eq = (prefix(a0)[2]-prefix(q0)[2])[sel]
        print('t256',label,'n',len(dr),'no R change',(dr==0).all(1).mean(),
              'R signed',signed(pred,dr).mean(),'drive signed',signed(eq,dq).mean(),
              'R leading edge',np.mean((abs(dr).argmax(1)==abs(pred).argmax(1))&(abs(dr).max(1)>0)))
    print('R t256 P-Q active raw initial signal signed',signed(contrast(w)[~b,4:20],(pp-qq)[~b,4:20]).mean())


def treatment(lock, plain, edits):
    key=lock['key']
    b=lock['B']
    nat=plain['Pev']
    rows = {}
    print('P2 raw timings, receiver agreement, deactivation and dose by arm')
    for tag in ['plain']+[a+str(s) for a in ARMS for s in (1,-1)]:
        ev = nat if tag=='plain' else edits['P'+tag+'ev']
        pred = lock['common' if tag=='plain' else tag]
        t,k=event(ev)
        active=t<CENSOR
        stat = {'selected':reached(ev,key),'exit':t<=512, 'age':np.minimum(t,1024),
                'any256':t<=256,'joint':joint(ev,pred),
                'censor':~active, 'correctPrefix':(key==k)&(t<=512)}
        end = plain['P8192'][b] if tag=='plain' else edits['P'+tag+'_8192']
        m = metrics(end,'P')
        stat.update(acc=m['acc'],S=m['S'],T=m['T'],flips=m['flips'],CE=m['CE'])
        rows[tag]=stat
        RAW['edit'+tag]=np.column_stack((t,k)).astype('i2')
        if tag!='plain':
            RAW['pre'+tag]=np.column_stack(event(pred)).astype('i2')
    table('Q1',rows,['age','any256','exit','selected','correctPrefix','joint','censor','acc','S','T','flips','CE'])
    p,m=rows['F1'],rows['F-1']
    effect={'selected+minus-':diff(p['selected'],m['selected']),'any+minus-':diff(p['exit'],m['exit']),
            'timeSavedSign':hit(m['age'],p['age']),'timeSaved':diff(m['age'],p['age']),
            'overSham':p['selected']-.5*(rows['R1']['selected'].astype(float)+rows['R-1']['selected']),
            'overPlain':diff(p['selected'],rows['plain']['selected']),
            'any256':diff(p['any256'],m['any256']),'acc8192':diff(p['acc'],m['acc']),
            'T8192':diff(p['T'],m['T']),'S8192':diff(p['S'],m['S'])}
    for tag in ('D','X','R'):
        effect['selection_vs_'+tag]=effect['selected+minus-']-diff(rows[tag+'1']['selected'],rows[tag+'-1']['selected'])
    for sign in ('1','-1'):
        ev=edits['PF'+sign+'ev']
        assert np.array_equal(ev[:, :3],edits['QF'+sign+'ev'][:, :3])
        assert np.array_equal(ev[:, 9:],edits['QF'+sign+'ev'][:, 9:])
        valid=ev[:,0]<CENSOR
        report('P2-edited'+sign,{'joint':rows['F'+sign]['joint'][valid]}, {'joint':('>',.80)})
    report('P2',effect,{'selected+minus-':('>',.20),'any+minus-':('>',.10),'timeSavedSign':('>',.60),
                        'overSham':('>',0.)},1997001)
    print('F+−F− selected only plus/minus',int((p['selected']&~m['selected']).sum()),
          int((~p['selected']&m['selected']).sum()),'slower/tied',int((p['age']>m['age']).sum()),
          int((p['age']==m['age']).sum()))
    audit=np.stack([ev[:,3:9] for label,ev in edits.items() if label.endswith('ev')])
    print('degenerate',audit[:,:,0].sum(),'max absolute cos(g,step), energy rel.err',
          audit[:,:,3:].max((0,1)),'F± mean sum step^2, edit^2',
          np.stack([edits['PF'+s+'ev'][:,4:6].mean(0) for s in ('1','-1')]))
    for teacher in TEACHER:
        for age in (256,512,1024,8192):
            vals = [edits[teacher+'F'+s+'_'+str(age)] for s in ('1','-1')]
            outcomes = [metrics(w,teacher) for w in vals]
            print(teacher,age,'± answer disagreement',np.mean(logits(vals[0]).argmax(2)!=logits(vals[1]).argmax(2)),
                  'accuracy',*(x['acc'].mean() for x in outcomes),'mean signed gap',*(x['T'].mean() for x in outcomes))


def ordinary(plain,rank):
    for lab in TEACHER:
        rows = {}
        for age in AGES:
            w=plain[lab+str(age)]
            z=logits(w)
            c=w[:,20:24]-w[:,28:32]
            row=metrics(w,lab,z)
            row.update(balanced=((c>0).sum(1)==2)&((c<0).sum(1)==2),
                       inputBoth=(w[:,:4].min(1)*w[:,:4].max(1)<0))
            rows[age]=row
            RAW['correct'+lab+str(age)] = mask(z[...,np.arange(16),Y_FOR(lab)]>np.maximum(
                z[...,1], z[...,np.arange(16),2-Y_FOR(lab)]))
        fields=['acc','S','low','high','prefix','partner','third','ties','balanced','inputBoth','T','CE']
        table('fixed '+lab,rows,fields+([] if lab=='N' else ['flips','allFlips','slopes']))
        report('P3-fixed-'+lab,{k:rows[8192][k] for k in ('S','low','high','acc','T')},
               {'S':('<',.02)} if lab=='P' else {})
        from engine import expand
        arms = {'rank':expand(rank[lab+'rank']), 'free from same':rank[lab+'free'],
                'native':plain[lab+'8192'][:len(rank['start'])]}
        print('rank starts',lab,'max singular energy fraction',
              np.mean(np.linalg.svd(plain[lab+'8192'][:,4:20].reshape(-1,4,4),compute_uv=False)[:,0]**2/
                      np.square(plain[lab+'8192'][:,4:20]).sum(1)))
        table('rank control', {k:metrics(w,lab) for k,w in arms.items()},['acc','S','low','high','T','CE'])
    verdict()


def Y_FOR(lab):
    from cube import Y
    return Y[{'P':0,'Q':1,'N':2}[lab]]


if __name__=='__main__':
    root = CACHE/sys.argv[1]
    lock,plain,edits,rank = [dict(np.load(root/(k+'.npz'))) for k in ('freeze','fixed','steer','rank')]
    first(lock,plain,edits)
    treatment(lock,plain,edits)
    ordinary(plain,rank)
    np.savez_compressed(root/'gates.npz',**RAW)
