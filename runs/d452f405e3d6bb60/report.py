"""Paired tests on frozen starts and exact Gaussian decision regions."""
from functools import lru_cache
from collections import Counter
import numpy as np
from acquire import *
from choices import geometry,compare,paired_mass
from rivals import simpler

np.set_printoptions(linewidth=170,precision=6,suppress=True)
NBOOT=20000
BOOT=1839000
tests=[]


@lru_cache(maxsize=3)
def bootstrap(n):
    r=np.random.default_rng(BOOT)
    return r.multinomial(n,np.full(n,1/n),size=NBOOT)/n


def estimate(x):
    a=np.asarray(x,float)
    values=bootstrap(len(a))@a
    return a.mean(0),*np.quantile(values,[.025,.975],axis=0)


def stat(name,x,bound=None,direction=1,lower=None):
    if not len(x):
        print('n=0',name)
        return
    mean,lo,hi=estimate(x)
    suffix=''
    if bound is not None:
        good=direction*mean>direction*bound
        suffix=f' {">" if direction>0 else "<"}{bound:g}'
        if lower is not None:
            good=good and lo>lower
            suffix+=f' lo>{lower:g}'
        suffix+=' pass' if good else ' MISS'
        tests.append((name,good))
    print(f'{name:<57} n={len(x):3} {mean:11.6f} [{lo:11.6f},{hi:11.6f}]{suffix}')
    return mean


def group(name,xs):
    x=np.column_stack(list(xs.values()))
    means,lo,hi=estimate(x)
    print(name,'n',len(x))
    for i,k in enumerate(xs): print(f'  {k:<40} {means[i]:10.6f} [{lo[i]:10.6f},{hi[i]:10.6f}]')


def quant(name,x):
    print(name,'n',len(x),'mean',np.mean(x),'q0/05/25/50/75/95/100',np.quantile(x,[0,.05,.25,.5,.75,.95,1]))


def names_of(kind):
    return dict(base=list(BASE),ordinary=ORD,altbase=ALT,event=NAMES,alternate=ALT_EV)[kind]


def role(w,panel):
    """w starts x ... x arms x 10, return aligned A,D and strong B,E."""
    j=panel['j'][:len(w)]
    p=panel['p'][:len(w)].reshape((-1,)+(1,)*(w.ndim-2))
    k=1-j;r=np.arange(len(w))
    return tuple(p*x for x in (w[r,...,j],w[r,...,8+j]-w[r,...,6+j],
                                 w[r,...,k],w[r,...,8+k]-w[r,...,6+k]))


def point(w):
    return np.stack([geometry(u)[1] for u in w.reshape(-1,10)]).reshape(w.shape[:-1]+(12,))


def outcomes(w,names,panel,label):
    tag=point(w)
    a,d,b,e=role(w,panel)
    signed=tag[...,0]
    print(label,'model-states',signed.size,'all-tied',np.sum(signed==2),'B<=0',np.sum(b<=0),'E>=0',np.sum(e>=0))
    print('  strict both',np.sum(signed==0),'A<0',np.sum(a<0),'A alone wrong',np.sum((a<0)!=(signed==0)),
          'D alone wrong',np.sum((d>0)!=(signed==0)),'A<0<D wrong',np.sum(((a<0)&(d>0))!=(signed==0)),
          'same inputs bilateral',np.sum((a*b>0)&(signed==0)))
    return tag


def summary(label,names,stats,panel,subset=None):
    z=stats if subset is None else stats[subset]
    p=panel['p'][:len(stats)]
    if subset is not None:p=p[subset]
    print(label,'n',len(z),'arm  sole p  both  sole -p  all tie | tie    acc0    acc1 strictOK  strictErr | label0: strict0 tie strict1   label1: strict0 tie strict1')
    for i,key in enumerate(names):
        x=z[:,i]
        row=x[:,0]
        print(f'{key:<10}',*(f'{np.sum(row==s):4}' for s in (p,0,-p,2)),*(f'{r:.6f}' for r in x[:,1:].mean(0)))


def curve(label,times,names,z,keys):
    print(label,'times',list(map(str,times)))
    for k in keys:
        x=z[:,:,names.index(k)]
        print(k,'both',np.sum(x[:,:,0]==0,0),'tie',x[:,:,1].mean(0).round(4),
              'acc0',x[:,:,2].mean(0).round(4),'acc1',x[:,:,3].mean(0).round(4))


def pairs(label,w,names,comparisons,details=()):
    """Decision effects include fixes and damage, both tie conventions and strict changes."""
    print(label,'n',len(w),'A vs B. argmax disagreement, fixes, damage, strict opposition, alt tie disagreement, categorical disagreement, fraction of argmax changes involving a tie')
    for u,v in comparisons:
        if u not in names or v not in names: continue
        i,j=names.index(u),names.index(v)
        q=[(geometry(row[i])[0],geometry(row[j])[0]) for row in w]
        vals=np.stack([compare(a,b) for a,b in q])
        r=vals.mean(0)
        print(f'{u:>9} {v:>9}',*(f'{x:.7f}' for x in r),f'{1-r[3]/r[0]:.7f}' if r[0] else 'undefined')
        if (u,v) in details:
            mass=np.stack([paired_mass(a,b) for a,b in q])
            print('  joint mean rows/columns strict0,tie,strict1 by true smaller index',mass.mean(0))
            f=vals[:,0]
            g=vals[:,3]
            bs=bootstrap(len(w))
            a=bs@f
            b=bs@g
            print('  tie fraction conditional percentile',np.quantile(1-b[a>0]/a[a>0],[.025,.975]) if np.any(a>0) else 'undefined')
            group('  paired outcomes',{'argmax':f,'fix':vals[:,1],'damage':vals[:,2],'strict opposition':g,
                   'strict change accuracy':mass[:,0,0,2]+mass[:,1,2,0]-mass[:,1,0,2]-mass[:,0,2,0]})


def yfun(z,names):
    return lambda k:(z[:,names.index(k),0]==0).astype(float)


def basetests(kind,q,panel):
    names=names_of(kind)
    w=q['w']
    n=len(w)
    z=outcomes(w,names,panel,kind)
    warm=z[:,13];late=z[:,-1]
    print('measured first sign times include any crossings after cut, 32769 for absent')
    for i,k in enumerate(names):
        f=q['first'][:,:,i]
        mask=(f<=WARM)
        print(f'{k:>10}','A,D by 16384',mask.sum(0),'by 32768',(f<=LATE).sum(0),'A returns through warm',np.sum(mask[:,0]&(role(w[:,13,i],panel)[0]>=0)))
    for time,stats,ws in ((WARM,warm,w[:,13]),(LATE,late,w[:,-1])):
        summary(f'{kind} {time}',names,stats,panel)
        pairs(f'{kind} {time}',ws,names,[('N','F'),('N','NQ4'),('FQ','F'),('FQ','FQ4'),('FA','FQ'),
            ('FQhit','FQ'),('FQ4dv','FQ4'),('Z','F'),('Z','N'),('Z','Q0'),('Z','X0'),('Z','Lit'),('NZ','N')],
            [('Z','F')] if kind=='base' else [])
        Y=yfun(stats,names)
        if kind=='base' and time==WARM:
            print('P1, P2')
            for a,b,level,order in [('N','F',.35,1),('N','NQ4',.35,1),('FQ4','F',.07,-1),('FQ','F',.15,-1),
                                    ('N','FQ',.30,1),('FX','F',.12,-1)]:
                stat(a+' minus '+b,Y(a)-Y(b),level,order)
            stat('FA minus FQ',Y('FA')-Y('FQ'),.20,lower=0)
            stat('Z both',Y('Z'),.92)
            for i in (2,3):stat('Z acc'+str(i-2),stats[:,names.index('Z'),i],.95)
            for b in ['F','Q0','X0','Zother','Zv','Zlen']:
                stat('Z minus '+b,Y('Z')-Y(b),.70,lower=.60)
            stat('Zm both',Y('Zm'),.85)
            for b in ('FQ4d','FQ4v'):
                stat('FQ4dv minus '+b,Y('FQ4dv')-Y(b),.25,lower=0)
            print('Parent positive and reverse order, exact aligned flips and paired discordance')
            for a,b in [('N','NQ4'),('FQ4','F'),('FQ','F'),('FA','FQ'),('Z','F'),('Z','Lit'),('Z','NZ')]:
                print(a,b,Counter(zip(Y(a).astype(int).tolist(),Y(b).astype(int).tolist())))
            for b in ('F','FQ4','FQ','Z','Lit'):
                m=int(Y(b).sum())
                if m in (0,n):
                    print(b, 'degenerate bootstrap. Exact one-sided 95% rare-category upper',1-.05**(1/n))
        if kind=='base' and time==LATE:
            stat('FQ minus F at 32768',Y('FQ')-Y('F'),.20,-1)
        estimates={'Z minus F':Y('Z')-Y('F'),'Z minus N':Y('Z')-Y('N'),'NZ minus N':Y('NZ')-Y('N'),
                   'Z minus Q0':Y('Z')-Y('Q0'),'Z minus X0':Y('Z')-Y('X0'),'FA minus FQ':Y('FA')-Y('FQ'),
                   'N minus F':Y('N')-Y('F'),'N minus NQ4':Y('N')-Y('NQ4'),'FQ minus F':Y('FQ')-Y('F')}
        for key in ['F','N','NZ','Q0','X0']:
            estimates['Z acc minus '+key]=stats[:,names.index('Z'),2]-stats[:,names.index(key),2]
        group(f'{kind} {time} contrasts',estimates)
        if kind=='base':
            for b in [0,1]:
                idx=panel['branch']==b
                group(f'prefix branch {b} {time}',{k:v[idx] for k,v in estimates.items()})
        if kind=='ordinary':
            a0,d0,b0,e0=role(w[:,0,0],panel)
            sole=(panel['side']==panel['p'])&(a0>0)
            for nm,idx in [('aligned sole',sole),('aligned sole A<.25',sole&(a0<.25)),('bilateral cut',panel['side']==0),
                           ('opposite signs',a0<0)]:
                if idx.sum()==0:continue
                summary('unselected '+nm,names,stats,panel,idx)
                group('unselected '+nm,{k:v[idx] for k,v in estimates.items()})
    curve(kind,GRID,names,z,[k for k in ['N','F','NQ4','FQ4','FQ','FA','Q0','X0','Z','NZ','FQ4dv'] if k in names])
    if kind=='base':
        print('cumulative |correction|, correction², L1 movement and max local norm error at warmup')
        for i,k in enumerate(names):
            logs=q['stats'][:,-1,i]
            print(k,*(np.median(logs[:,i]) for i in [3,12,15]),np.max(logs[:,6]))
        for u in (7,9,13,18):
            a,d,b,e=role(w[:,u],panel)
            print('aligned mean A,D and counts A<0,D>0',GRID[u])
            for k in ['N','F','NQ4','FQ4','FQ8','FQ12','FQ','FX','FA','Z','Q0','X0','FQ4dv']:
                i=names.index(k)
                print(k,a[:,i].mean(),d[:,i].mean(),np.sum(a[:,i]<0),np.sum(d[:,i]>0))
        for k in ('FQ4','FQ','Z','Q0','X0','Lit'):
            i=names.index(k)
            print('first A<0 but sole at warm',k,np.sum((q['first'][:,0,i]<=WARM)&(warm[:,i,0]!=0)))
    return z

def eventtests(kind,q,panel,e,f,reg):
    primary=kind=='event'
    n=len(q['seed']);names=names_of(kind)
    ok=e['t'][:n]<=WARM-SENTINEL
    c=np.flatnonzero(ok)
    print(kind,'complete 512 before warm',len(c),'of',n,'late/censored',q['seed'][~ok])
    zs={}
    for name in ['land','release','warm','later']:
        zs[name]=outcomes(q[name],names,panel,kind+' '+name)
    z={k:x[ok] for k,x in zs.items()}
    sub={k:x[c] for k,x in panel.items()}
    fo={k:x[c] for k,x in f.items()}
    ev={k:x[c] for k,x in e.items()}
    glob=[NAMES.index(k) for k in names]
    print('threshold check time (post-event) includes 512 sentinel. First D>0 strictly post-event.')
    print('events',len(c),'A<0<D at event',np.sum(role(ev['state'][:,0],sub)[1]>0))
    for w,key,times in [('land','post',LAND),('later','late',GRID[14:])]:
        curve(kind+' '+key,times,names,z[w],[k for k in ['Z','c0','cL','c4','c25','d-12','d12','f0','f96','f192','atc0','atcL','atc4','atc25'] if k in names])
    statset=[('d12','d-12'),('d4','d-4'),('d-12','d-36'),('d36','d12'),('late','early'),
             ('atcL','atc0'),('atc4','atc25'),('Z','f0'),('fastEarly','d-12')]
    for time,stats,ws in [('release',z['release'],q['release'][c]),('+512',z['land'][:,-1],q['land'][c,-1]),
                          (WARM,z['warm'],q['warm'][c]),(LATE,z['later'][:,-1],q['later'][c,-1])]:
        summary(f'{kind} {time}',names,stats,sub)
        pairs(f'{kind} {time}',ws,names,statset,[('d12','d-12')] if primary else [])
        i,j=names.index('d12'),names.index('d-12')
        Y=yfun(stats,names)
        gap=Y('d12')-Y('d-12')
        cost=stats[:,i,2]-stats[:,j,2]
        other=stats[:,i,3]-stats[:,j,3]
        counts=Counter(zip(Y('d-12').astype(int).tolist(),Y('d12').astype(int).tolist()))
        print('rescue order d-12,d12',counts)
        if primary and time==WARM:
            print('P4')
            stat('Y gap h*+12 vs h*−12',gap,.78,lower=.65)
            stat('Y h* ±4',Y('d4')-Y('d-4'),.45)
            for a,b,level in [('d-12','d-36',.55),('d36','d12',.55),('late','early',.32)]:
                stat('Y gap over '+a+'/'+b,gap-Y(a)+Y(b),level)
            stat('argmax accuracy gap',cost,.23,lower=.16)
            stat('other-tie accuracy gap',other,.23,lower=.16)
            stat('C x4 minus x.25 at +12',Y('atc4')-Y('atc25'),.37,lower=0)
            stat('L sham minus C zero at +12',Y('atcL')-Y('atc0'),.53,lower=0)
            A,D,_,_=role(q['release'][c],sub)
            same=(A[:,i]<0)&(A[:,j]<0)&(D[:,i]<0)&(D[:,j]<0)
            stat('A,D negative at both releases',same,.80)
            stat('Y gap within A,D negative',gap[same],.70)
            signs=((z['release'][:,i,0]!=0)&(z['release'][:,j,0]==z['release'][:,i,0]))
            stat('Y gap within same sole winner at both releases',gap[signs])
            bothneg=(D[:,i]<0)&(D[:,j]<0)
            print('both D negative at releases',bothneg.sum(),'fraction same support',signs.mean())
            mat=np.stack([compare(geometry(x[i])[0],geometry(x[j])[0]) for x in ws])
            prop=1-mat[:,3].sum()/mat[:,0].sum()
            print('fraction involving tie',prop,'>.9',prop>.90)
            tests.append(('fraction changes involving ties',prop>.90))
            # Adjacent cycled donors couple rows. Repeat with a circular moving-block interval.
            g=gap-Y('late')+Y('early')
            rg=np.random.default_rng(BOOT)
            starts=rg.integers(0,len(g),(NBOOT,(len(g)+7)//8))
            b=np.mean([g[(starts+h)%len(g)].mean(1) for h in range(8)],0)
            print('cycled difference circular block 8 percentile',np.quantile(b,[.025,.975]))
            print('all seed misses +12 vs −12',sub['seed'][gap!=1])
        elif primary and time==LATE:
            stat('Y gap at 32768',gap,.68)
            stat('accuracy gap at 32768',cost,.18)
        group(f'{kind} {time} effects',dict(Y=gap,accuracy=cost,alt=other,
             tie=stats[:,i,1]-stats[:,j,1],strictCorrect=stats[:,i,4]-stats[:,j,4],
             strictWrong=stats[:,i,5]-stats[:,j,5],gain4vsQuarter=Y('atc4')-Y('atc25'),
             shamVsZero=Y('atcL')-Y('atc0'),gain4AtEarly=Y('fastEarly')-Y('d-12')))
        if time in (WARM,LATE):
            un=zs['warm'] if time==WARM else zs['later'][:,-1]
            group(f'{kind} {time} all starts including censoring',dict(
                Y=(un[:,i,0]==0)*1.-(un[:,j,0]==0),acc=un[:,i,2]-un[:,j,2]))
    if primary:
        print('P4 responder stratification')
        side=role(q['release'][c],sub)
        for k in ('d-12','d12'):
            ix=names.index(k)
            quant(k+' A release',side[0][:,ix]);quant(k+' D release',side[1][:,ix])
            print('accuracy at release vs 512 vs warm vs 32768')
            for a in [z['release'][:,ix],z['land'][:,-1,ix],z['warm'][:,ix],z['later'][:,-1,ix]]:
                print('both',np.sum(a[:,0]==0),'correct >.95',np.sum(a[:,2]>.95),
                      'ties >.10',np.sum(a[:,1]>.10),'both and <=.875',np.sum((a[:,0]==0)&(a[:,2]<=.875)))
    print('P3' if primary else 'Alternate P3')
    A,D,B,E=role(ev['state'][:,0],sub)
    trueA=q['tau'][c].copy()
    trueA[A<=-.01]=0
    tau=fo['tau']
    actual=trueA[:,:5]
    pred=tau[:,:5]
    target=actual[:,0]
    error=np.abs(pred-actual)
    for i,key in enumerate(GAINS):
        if primary: stat('time to a≥.01 MAE '+key,error[:,i],8 if i==0 else 15,-1)
        else: stat('time to a≥.01 MAE '+key,error[:,i])
        print(' ',key,'abs<5',np.mean(error[:,i]<5),'censored forecast/obs',np.sum(pred[:,i]>=512),np.sum(actual[:,i]>=512),
              'bias',np.mean(pred[:,i]-actual[:,i]),'worst',np.max(error[:,i]))
    challengers={k:abs(tau[:,i]-target) for k,i in [('clear m',5),('freeze C',6),('drift only',7)]}
    challengers.update({k:abs(x[c,0]-target) for k,x in reg.items()})
    group('MAE to a≥.01 controls',challengers)
    slow=tau[:,0]>=48
    zero=actual[:,1]-target
    if primary:
        stat('advantage vs frozen C',challengers['freeze C']-error[:,0],10)
        stat('advantage vs log amplitude',challengers['amplitude']-error[:,0],4)
        stat('zero delay',zero,35)
        stat('zero vs L delay',actual[:,1]-actual[:,2],30)
        stat('zero delay in slow',zero[slow],125)
        stat('quarter vs 4 delay in slow',(actual[:,4]-actual[:,3])[slow],45)
    for i,j in [(1,0),(1,2),(4,3)]:
        estimated=pred[:,i]-pred[:,j];truth=actual[:,i]-actual[:,j]
        group(f'predicted delay {GAINS[i]} − {GAINS[j]}',dict(forecast=estimated,realized=truth,
              MAE=abs(estimated-truth),absoluteIgnoringEffect=abs(truth)))
    for lab,test in [('all',np.ones(len(c),bool)),('slow',slow),('other',~slow)]:
        if test.any(): print(lab,'n',test.sum(),'actual mean',actual[test].mean(0),'forecast mean',pred[test].mean(0))
    for i in np.argsort(-error.max(1))[:6]:
        print('growth miss',sub['seed'][i],ev['t'][i],fo['h'][i],pred[i],actual[i])
    for i in range(5):
        bad=np.flatnonzero(error[:,i]>=15)
        print('growth abs err>=15',GAINS[i],len(bad),sub['seed'][bad])
    print('P5' if primary else 'Alternate P5')
    truth=q['d'][c,0]
    rows={f'polar{m}':abs(fo['d'][:,i,0]-truth) for i,m in enumerate(MODELS)}
    rows.update({k:abs(x[c,1]-truth) for k,x in reg.items()})
    rows['growth+90']=abs(np.minimum(tau[:,0]+90,512)-truth)
    fixed=np.median(np.load(HERE/'development.npz')['rev'])
    rows['constant']=abs(fixed-truth)
    group('first D>0 MAE under continued Z',rows)
    if primary:
        stat('D time MAE',rows['polar5'],9,-1)
        for a,level in [('constant',6),('growth+90',6),('polar4',1)]:
            stat('D time advantage vs '+a,rows[a]-rows['polar5'],level)
    ids=(np.abs(fo['d'][:,0,0]-truth)>=15)
    print('D abs err>=15',np.c_[sub['seed'][ids],truth[ids],fo['d'][ids,0,0]])
    print('Z post-event timing A>=.01, D>0, percentiles')
    quant('time a>=.01',target);quant('time D>0',truth);quant('D lag',truth-target)
    for i in range(1,5):
        group('D gain '+GAINS[i],{'actual shift':q['d'][c,i]-truth,'forecast shift':fo['d'][:,0,i]-fo['d'][:,0,0],
              'MAE':abs(q['d'][c,i]-fo['d'][:,0,i])})
    fixed_names=[f'f{x}' for x in FIXED]
    adaptive_names=[f'd{b}' for b in SHIFTS]+['atc0','atcL','atc4','atc25']
    for label,keys in [('fixed',fixed_names),('adaptive',adaptive_names),('all',names)]:
        present=[k for k in keys if k in names]
        ids=[names.index(k) for k in present]
        pick=[NAMES.index(k) for k in present]
        iswin=z['warm'][:,ids,0]==0
        hold=q['hold'][c][:,ids]
        guess={f'polar{m}':fo['win'][:,i,pick] for i,m in enumerate(MODELS)}
        guess.update({k:hold>=x[c,2,None] for k,x in reg.items()})
        guess.update({'growth+65':hold>=tau[:,0,None]+65,'duration96':hold>=96,
             'immediate':np.ones_like(iswin),'copy release':z['release'][:,ids,0]==0})
        a,d,_,_=role(q['release'][c][:,ids],sub)
        guess.update({'A release':a<0,'D release':d>0,'both signs at release':(d>0)&(a<0)})
        hits={k:(x==iswin).mean(1) for k,x in guess.items()}
        group(label+' warm bilateral classification',hits)
        for k in ['polar5','duration96','growth+65','all','D release']:
            print(k,'n eligible',len(iswin),'hits out of',iswin.size,np.sum(guess[k]==iswin),
                  'all exact',np.all(guess[k]==iswin,axis=1).sum(),'errors per arm',np.sum(guess[k]!=iswin,axis=0))
        if primary and label=='fixed':
            stat('fixed warm hits',hits['polar5'],.92)
            stat('fixed improvement vs 96',hits['polar5']-hits['duration96'],.06)
            stat('fixed improvement vs growth+65',hits['polar5']-hits['growth+65'],.03)
        if primary and label=='adaptive':
            stat('adaptive warm hits',hits['polar5'],.84)
        if label=='fixed':
            print('fixed grid',present,'observed bilateral',iswin.sum(0),'forecast',guess['polar5'].sum(0),
                  'nonmonotonic',np.sum((np.diff(iswin.astype(int),axis=1)<0).any(1)))
        if label!='all':
            bad=np.any(guess['polar5']!=iswin,1)
            print(label,'seeds with any miss',sub['seed'][bad])
    return zs


def template(p,both):
    # Ideal min for two winners, otherwise the incumbent on Y>max(0,X) with exact ties elsewhere.
    a=p*np.array([-1. if both else 1.,1.])
    d=p*np.array([1. if both else -1.,-1.])
    return np.r_[a,-1.,0.,0.,-1.,0.,0.,d]


def decision_forecasts(panel,e,f,q,kind,reg):
    """Actual decisions and exact agreement, scored separately from existence of a strict winner."""
    idx=np.flatnonzero(e['t'][:len(q['seed'])]<=WARM-512)
    names=names_of(kind)
    keys=GAINS+['d-12','d12','atc0','atcL','atc4','atc25','fastEarly']
    if kind=='event':keys+=[f'f{x}' for x in FIXED]
    else:keys+=[k for k in ('f0','f96','f192') if k in names]
    source=load(HERE/'development.npz')
    prior=np.median(source['rev'])
    v=[];error=[];evol=[]
    for i in idx:
        p=panel['p'][i]
        ideal=[geometry(template(p,b))[0] for b in (False,True)]
        initial=geometry(e['state'][i,0])[0]
        records=[]
        for k in keys:
            m=names.index(k);r=NAMES.index(k)
            row=[]
            for u,h in enumerate(POST):
                w=q['land'][i,np.searchsorted(LAND,h),m]
                pred,stats=geometry(f['w'][i,u,r])
                truth,obs=geometry(w)
                verdict=f['win'][i,0,r]
                hold=q['hold'][i,m]
                teach=(h>=f['tau'][i,GAINS.index(k) if k in GAINS else 0]+90) and hold>=f['tau'][i,0]+65
                winner=ideal[int(stats[0]==0)]
                agreement=compare(pred,truth)
                # The sign rule uses the same polar trajectory's support and an idealized decision region.
                controls=[initial,winner,ideal[int(teach)],ideal[int(h>=prior and hold>=96)],ideal[1]]
                other=[compare(g,truth)[0] for g in controls]
                row.append([*agreement,*other,stats[2],obs[2],stats[1],obs[1],stats[0]==obs[0]])
            records.append(row)
        v.append(records)
        end=[]
        for k in keys:
            m=names.index(k);r=NAMES.index(k)
            w=q['warm'][i,m];actual,info=geometry(w)
            model=geometry(f['w'][i,-1,r])[0]
            dur=q['hold'][i,m]
            guess=[model,ideal[int(f['win'][i,0,r])],ideal[int(dur>=96)],ideal[int(dur>=f['tau'][i,0]+65)],
                   ideal[int(dur>=reg['all'][i,2])],ideal[1],initial]
            end.append([compare(g,actual)[0] for g in guess])
        error.append(end)
    v=np.asarray(v);error=np.asarray(error)
    print(kind,'exact forecast on same inputs. First-index disagreement, conditional on event. No iid panels used here.')
    # Entries 0..5 compare, 6..10 controls, 11..15 accuracy/tie/support.
    for title,chosen in [('Z',['Z']),('gains',GAINS),('adaptive',CROSS[:2]+CROSS[4:]),
                         ('fixed',[k for k in keys if k.startswith('f') and k!='fastEarly'])]:
        ii=[keys.index(k) for k in chosen]
        s=v[:,ii].mean(1)
        print(title,'times',POST)
        for var,u in (('argmax disagreement',0),('strict opposite',3),('opposite tie policy',4),('ternary disagreement',5),
                      ('copy event',6),('same support ideal',7),('growth+90 ideal',8),('duration ideal',9),('perfect min',10),
                      ('forecast accuracy',11),('actual accuracy',12),('forecast ties',13),('actual ties',14),('same support',15)):
            print(' ',var,s[:,:,u].mean(0).round(6))
        group(title+' pooled decision comparisons',{
            'argmax disagreement':s[:,:,0].mean(1),'strict opposition':s[:,:,3].mean(1),
            'advantage over growth template':(s[:,:,8]-s[:,:,0]).mean(1),
            'advantage over same support template':(s[:,:,7]-s[:,:,0]).mean(1),
            'mean abs accuracy error':abs(v[:,ii][...,11]-v[:,ii][...,12]).mean((1,2)),
            'mean abs tie error':abs(v[:,ii][...,13]-v[:,ii][...,14]).mean((1,2))})
        group(title+' warm decision disagreement',dict(zip(('use +512 forecast','polar idealized','duration 96','growth+65',
              'fitted features','perfect min','copy event'),error[:,ii].mean(1).T)))
    return v


def report():
    panel,events,f=agenda(HERE)
    ordinary=load(HERE/'ordinary_prefix.npz')
    n=len(panel['seed'])
    t=events['t']
    eligible=t<=WARM-512
    print('PCG64 seed',BOOT,'draws',NBOOT,'paired pointwise percentile CIs on starts. No multiplicity correction.')
    print('T N',n,'U/D',np.bincount(panel['branch']),'event before warm',np.sum(t<=WARM),'complete',sum(eligible))
    print('censored seeds',panel['seed'][t>WARM])
    quant('t first Z A<0',t);quant('h*',f['h'][eligible])
    print('h*=1 or 384',np.sum(f['h']==1),np.sum(f['h']==384))
    canonical_w=np.stack([canonical(s,j,p) for s,j,p in zip(events['state'],panel['j'],panel['p'])])
    reg=simpler(canonical_w,t,f['tau'][:,0])
    for v,key in [(0,'A'),(1,'C'),(2,'L'),(3,'J'),(4,'D'),(5,'B'),(6,'K'),(7,'E')]:
        quant('event '+key,canonical_w[eligible,0,v])
    print('event tiny A, tiny C, both abs<1e−6',*(np.sum(abs(canonical_w[eligible,0,k])<1e-6) for k in (0,1)),
          np.sum((abs(canonical_w[eligible,0,:2])<1e-6).all(1)))
    z={}
    for kind in ('base','ordinary','altbase','event','alternate'):
        path=HERE/(kind+'.npz')
        if not path.exists():continue
        q=load(path)
        panel_here=ordinary if kind=='ordinary' else panel
        print('\nDATA',kind,len(q['seed']),digest(*q.values()))
        np.testing.assert_array_equal(q['seed'],panel_here['seed'][:len(q['seed'])])
        if kind in ('base','ordinary','altbase'):
            z[kind]=basetests(kind,q,panel_here)
        else:
            z[kind]=eventtests(kind,q,panel,events,f,reg)
            decision_forecasts(panel,events,f,q,kind,reg)
    for main,other,keys in [('base','altbase',ALT),('event','alternate',ALT_EV)]:
        if other not in z: continue
        def endpoints(kind):
            return (z[kind]['warm'],z[kind]['later'][:,-1]) if main=='event' else (z[kind][:,13],z[kind][:,-1])
        for time,base,alt in zip((WARM,LATE),endpoints(main),endpoints(other)):
            print('independent stream same starts',main,time,'n',len(alt))
            for key in keys:
                x=base[:len(alt),names_of(main).index(key)];y=alt[:,keys.index(key)]
                print(key,'both1,both2,changed support',np.sum(x[:,0]==0),np.sum(y[:,0]==0),np.sum(x[:,0]!=y[:,0]),
                        'mean abs accuracy diff',abs(x[:,2]-y[:,2]).mean())
    misses=[key for key,ok in tests if not ok]
    print('\nthreshold tests',len(tests),'misses',len(misses))
    print('missed:',misses)


if __name__=='__main__':report()
