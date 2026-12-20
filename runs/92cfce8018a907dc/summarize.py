"""Model-centered noise-corrected summaries and paired bootstrap."""
from collections import defaultdict
from functools import cache
import csv
import sys
from pathlib import Path
import gzip
from control import *

ROOT=DIR/'.tmp'
P=20_000
KEYS=['A','A0','A2.0','one','roll','donor','sec','line','sign0.5','axes','quad','curve',
      'R7_all','R28_all','R84_all','blend']


def rows(name):
    p=ROOT/(name+'.tsv')
    f=p.open() if p.exists() else gzip.open(str(p)+'.gz','rt')
    with f:
        yield from csv.reader(f,delimiter='\t')


def load(name):
    rr=rows(name)
    columns=next(rr)
    array={}
    for row in rr:
        b,j,s=map(int,row[:3])
        if name=='moments':
            key=row[3]
            for col,v in zip(columns[4:],row[4:],strict=True):
                if col not in array:
                    array[col]={}
                if key not in array[col]:
                    array[col][key]=np.full((6,J+1,3),np.nan)
                array[col][key][b,j,s]=float(v)
        else:
            for col,v in zip(columns[3:],row[3:],strict=True):
                if col not in array:
                    array[col]=np.full((6,J+1,3),np.nan)
                array[col][b,j,s]=float(v)
    if name=='moments':
        data={k:np.stack(list(v.values()),axis=-1) for k,v in array.items()}
        data['sqbias']=data['bias']**2-(data['mvar']+data['total']-data['within']*(1-1/REPS)-2*data['mcov'])/N
        return data,list(array['total'])
    return array


@cache
def weights_boot():
    p=rng(5615000).multinomial(J,np.ones(J)/J,size=(P,6))
    return p.reshape(P,-1)/(6*J)


def bootstrap(a):
    x=a[:,:J,1:]
    assert np.isfinite(x).all() and np.isfinite(a[:,J,0]).all()
    return (weights_boot()@x.reshape(6*J,-1)).reshape(P,*x.shape[2:])


def means(a):
    return np.concatenate([a[:,J,0].mean(axis=0,keepdims=True),a[:,:J,1:].mean((0,1))])


def bybase(a):
    return np.concatenate([a[:,J,:1],a[:,:J,1:].mean(axis=1)],1)


def band(title,actual,reps,goals=None):
    # All entries are arrays ordered .002, .004. Reuse paired multinomial draws.
    y=np.stack(list(actual.values()),-1)
    r=np.stack(list(reps.values()),-1)
    dev=r-y
    sd=r.std(axis=0,ddof=1)
    q=np.quantile(np.max(np.abs(dev/np.maximum(sd,1.e-16)),axis=(1,2)),.95)
    print(f'\n{title}  joint 95% max-t = {q:.4f} over {y.size} quantities')
    print('                             .002                             .004')
    for i,name in enumerate(actual):
        vals=[]
        for j in range(2):
            m=y[j,i]
            lo=m-q*sd[j,i];hi=m+q*sd[j,i]
            if goals is not None:
                bound,sgn=goals[name]
                a,b=sorted([sgn*(lo-bound),sgn*(hi-bound)])
                verdict='+' if a>0 else '-' if b<0 else '?'
            else:
                verdict=''
            vals.append(f'{m:8.5f} [{lo:8.5f},{hi:8.5f}]{verdict}')
        print(f'{name:22s}',*vals)
    if goals is not None:
        print('Pointwise percentile 95% intervals, same order')
        for i,name in enumerate(actual):
            u=np.quantile(r[:,:,i],[.025,.975],axis=0)
            print(f'{name:22s}',*(f'[{lo:.6f},{hi:.6f}]' for lo,hi in u.T))


def metrics(x):
    v,d,c=x['within'],x['hvar'],x['cov']
    b=x['total']-v
    safe=lambda x: np.maximum(x,1e-99)
    power=c*c/safe(d)
    fixed=lambda w: (2*w*c-w*w*d)/v
    return dict(unit=fixed(1.),shrink=fixed(.75),half=fixed(.5),oracle=power/v,coef=c/safe(d),
                share=v/x['total'],uncond=power/x['total'],ufix=fixed(1.)*v/x['total'],
                rho=c/np.sqrt(safe(d)*v),raw=(x['mcov']+c)**2/((x['mvar']+d)*x['total']),
                between=x['mcov']**2/safe(x['mvar']*b),cost=(x['setup']+x['draw']+FWD)/FWD*(1.-power/x['total']),
                direct=(2*x['cy']-x['vc'])/x['total'],ratio=x['cmse']*x['setup']/(FWD*v),**x)


def vector(x,key,i):
    return x[key][...,i]


def primary():
    data,names=load('moments')
    stats=metrics({k:means(v) for k,v in data.items()})
    bstat=metrics({k:bybase(v) for k,v in data.items()})
    print('\nMAIN    model-centered means per scale. Fixed=c1, opt=one pooled oracle coefficient. U=unconditional.')
    print('rho signed conditional correlation. rawR2 between+within from uncentered H. meanR2 between-only.')
    print('bias, cmse are standalone m minus conditional accuracy and reference-corrected squared error.')
    print('m/iid cmse / ideal iid at fractional anchor cost. work product=whole oracle risk / matched iid.')
    for s,level in enumerate(SCALES):
        print(f'\nscale {level:.3f}  p={stats["truth"][s,0]:.7f} total={stats["total"][s,0]:.7f} within={stats["within"][s,0]:.7f} within/total={stats["share"][s,0]:.5f}')
        print('method           setup draw      rho    fixed    c=.75    c=.50      opt     coef     Ufix     Uopt    rawR2   meanR2     bias      cmse    m/iid  product   ctrMean  directU')
        for i,key in enumerate(names):
            v=stats
            vals=[v[z][s,i] for z in ['rho','unit','shrink','half','oracle','coef','ufix','uncond','raw','between','bias','cmse','ratio','cost','center','direct']]
            parts=[f'{a:8.5f}' for a in vals]
            if key in ('zmean','umax') or key.endswith('_inside'):
                parts[9:13]=['       -']*4
            print(f'{key:16s}{v["setup"][s,i]:6.0f}{v["draw"][s,i]:5.0f}', ' '.join(parts))
        print('Per-base A. Total V, within V, A fixed, oracle, unconditional oracle, conditional mean MSE, and mean signed ideal bias')
        for b,base in enumerate(BASES):
            print(f'{base:8s}',*(f'{bstat[q][b,s,0]:.6f}' for q in ['total','within','unit','oracle','uncond','cmse','bias']))
        print('Per-base conditional oracle gain')
        print('model        '+' '.join(f'{k:>9s}' for k in KEYS))
        for b,base in enumerate(BASES):
            print(f'{base:12s}',*(f'{bstat["oracle"][b,s,names.index(k)]:9.5f}' for k in KEYS))
        print('A, A2, sign, nonlinear bias² corrected for finite context count')
        for k in ['A','A2.0','sign0.5','R28_all','R84_all','curve','blend']:
            i=names.index(k)
            print(f'{k:12s} {stats["sqbias"][s,i]:.8g}  P(measured conditional covariance<0 and truth varies) {stats["doubt"][s,i]:.5f}  decision vs Y mismatch {stats["hard_disagree"][s,i]:.5f}')
        if s:
            raw=metrics({k:v[:,:J,s] for k,v in data.items()})
            for k in ['A','A2.0','sign0.5','R28_all','R84_all','curve','blend']:
                i=names.index(k)
                q=raw['oracle'][...,i]
                print(f'{k:12s} per-model oracle range {q.min():.5f}..{q.max():.5f} count oracle >=.35 {(q>=.35).sum()}/192 fixed gain<0 {(raw["unit"][...,i]<0).sum()}/192')
    ii=[names.index(k) for k in ['A','roll','donor','zmean','umax','sign0.5','A2.0','A0','line','axes','quad','curve','R28_all','R84_all','blend','one']]
    vals={k:v[...,ii] for k,v in data.items() if k in ('within','cov','hvar','total','setup','draw','mvar','mcov','cmse','vc','cy')}
    mid=metrics({k:means(v)[1:] for k,v in vals.items()})
    boot=metrics({k:bootstrap(v) for k,v in vals.items()})
    def tests(a):
        op=a['oracle']
        out={'P1.fixed >=.35':a['unit'][...,0],'P1.oracle >=.35':op[...,0]}
        for j,k in enumerate(['roll','donor','zmean','umax'],1):
            out['P2.vs '+k+' >0']=op[...,0]-op[...,j]
        return {**out,'P2.Uopt >0':a['uncond'][...,0],'P3.sign <.35':op[...,5],'P3.work >1':a['cost'][...,0]}
    keys=tests(mid)
    goals=dict(zip(keys,[(.35,1)]*2+[(0,1)]*5+[(.35,-1),(1,1)]))
    band('PREREGISTERED (+ cleared, - refuted, ? unresolved)',keys,tests(boot),goals)
    def extra(a):
        out={}
        for i in (6,7,8,9,10,11,12,13,14,15):
            out[names[ii[i]]+' opt']=a['oracle'][...,i]
            if i in (11,12,13,14):
                out[names[ii[i]]+' c=.75']=a['shrink'][...,i]
                out[names[ii[i]]+' c=1']=a['unit'][...,i]
        out['U fixed']=a['ufix'][...,0]
        out['A m/iid']=a['ratio'][...,0]
        out['A rawR2']=a['raw'][...,0]
        out['A betweenR2']=a['between'][...,0]
        out['within/total']=a['share'][...,0]
        return out
    band('Secondary conditional & unconditional effects',extra(mid),extra(boot))


def projection():
    data=load('projection')
    names=['A','roll','axes','two','Aaxes','sign','signA','group','groupA','fourth']
    def results(x):
        out={k:1.-x[k]/x['fresh'] for k in names}
        for k in ['A','joint']:
            c,v,d=[x[k+'_'+key] for key in ('cov','v','var')]
            out[k+' fixed']=(2*c-d)/v
            out[k+' opt']=c*c/(v*d)
            out[k+' cmse']=x[k+'_cmse']
        out['joint-A opt']=out['joint opt']-out['A opt']
        for key in ('err','cond'):
            z,t,g,r=[x[key+'_'+k] for k in 'zxgr']
            out[key+' z']=z
            out[key+' CDF share']=(z-t)/z
            out[key+' gates share']=.5*(t-g+r)/z
            out[key+' rival share']=.5*(t-r+g)/z
        for k in ('rivalchange','rivalmiss','switch','joint_center','fresh'):
            out[k]=x[k]
        return out
    allbases=results({k:means(v) for k,v in data.items()})
    band('Projection information limits and factorial error audit (exploratory)',
         {k:v[1:] for k,v in allbases.items()},results({k:bootstrap(v) for k,v in data.items()}))
    print('Per-base ceilings, conditional on C plus the named summary. Axes from finite differences.')
    print('scale model      '+' '.join(f'{k:>9s}' for k in names))
    base=results({k:bybase(v) for k,v in data.items()})
    for s,sig in enumerate(SCALES):
        for b,tag in enumerate(BASES):
            print(f'{sig:5.3f} {tag:10s}',*(f'{base[k][b,s]:9.5f}' for k in names))
        print(f'{sig:5.3f} {"all":10s}',*(f'{allbases[k][s]:9.5f}' for k in names))


if __name__=='__main__':
    ROOT=DIR/sys.argv[1]
    for task in sys.argv[2:]:
        globals()[task]()
