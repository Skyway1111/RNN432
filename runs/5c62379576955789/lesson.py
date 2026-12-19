"""Input-specific teaching, pure response and choice contrasts."""
import sys
from time import process_time

import numpy as np
from scipy.special import logsumexp

from az.field import unpack
from triples import (COUNT, LATE, POWER, DEN, SAVE, TARGET, Results, answer, center, digest,
                     groups, hidden, normal, pair, stamp, weights)


def data(dev):
    seeds = (1937520,1937521) if dev else (1926001,1926002)
    x = np.vstack([normal(s,65536) for s in seeds])
    t = groups(x,True)
    y = answer(x)
    print('lesson panel',seeds,len(x),'sha',digest(x,t,y),'power',POWER,*DEN)
    stamp('power check',(t*t).sum(2).mean(0))
    stamp('target check',pair(TARGET[y],t)/DEN)
    stamp('cross check',pair(t[:,0],t)/DEN)
    return x,t,y


def chunk(w,x,t,y):
    a,r,o = w
    d8 = hidden(w,x[:,:8])@r.T
    d = np.maximum(d8+x[:,8,None]*a,0)@r.T
    s = d+x[:,9,None]*a
    h = np.maximum(s,0)
    z = center(h@o.T)
    c = z.argmax(1)
    pred = TARGET[c]
    s9 = np.maximum(d8,0)@r.T+x[:,9,None]*a
    def contrasts(j,ref):
        # The reference sets just the corresponding input to zero, so its population
        # product with T_j vanishes for every weight. Keep raw terms for comparison.
        v = t[:,j]@o
        abst = np.maximum(ref,0)
        change = h-abst
        carry = (s-ref)*.5
        q = (abst@o.T).argmax(1)
        return np.array([np.sum(v*change), np.sum(v*carry),
                         np.sum((pred-TARGET[q])*t[:,j])])/DEN[j]
    u = np.r_[np.sum(c==y), np.sum(logsumexp(z,axis=1)-z[np.arange(len(y)),y]),
              np.sum(z*z), pair(z,t)*len(x)/DEN, pair(pred,t)*len(x)/DEN,
              contrasts(0,s9),contrasts(1,d)]
    return u,c


FIELDS = ('acc','CE','rms','raw9','raw10','raw3','choice9','choice10','choice3',
          'I9','L9','anch9','I10','L10','anch10')


def evaluate(w,data):
    rows = [chunk(w,*(a[j:j+4096] for a in data)) for j in range(0,len(data[0]),4096)]
    v = dict(zip(FIELDS,sum(u for u,c in rows)/len(data[0])))
    v['rms'] = np.sqrt(v['rms'])
    for j in ('9','10'):
        v['V'+j] = v['I'+j]-v['L'+j]
        v['Z'+j] = v['I'+j]/v['rms']
        v['rawZ'+j] = v['raw'+j]/v['rms']
    return v,np.concatenate([c for _,c in rows])


def summarize(table,age):
    rows = [v for v in table if ('N',age) in v]
    b = Results(len(rows))
    def get(tag,key,k=age):
        return np.array([v[tag,k][key] for v in rows])
    def report(key,vals,cut=None,upper=False):
        b.report(f'H2.{age}.{key}',vals,cut,upper)
    def native(key):
        return get('N',key)
    tags = [tag for tag,k in rows[0] if k==age]
    for tag in tags:
        for key in ('acc','rms','I9','I10','Z9','Z10','choice9','choice10','V9','L9'):
            report(tag+'.'+key,get(tag,key))
    if age==1024:
        return
    main = age==4096
    rise = sum(native('Z'+j)-get('N','Z'+j,1024) for j in ('9','10'))/2
    report('rise',rise,.015 if main else None)
    report('native.9-10',native('Z9')-native('Z10'),.008 if main else None)
    for tag in tags[1:]:
        report('N-'+tag+'.acc',native('acc')-get(tag,'acc'))
    for stem in ('I','Z','choice','rawZ','anch'):
        a,d = stem+'9',stem+'10'
        diff9 = get('D10',a)-get('D9',a)
        diff10 = get('D9',d)-get('D10',d)
        report(stem+'.target9',diff9)
        report(stem+'.target10',diff10)
        report(stem+'.asymmetry',diff9-diff10,0. if main and stem=='Z' else None)
        report(stem+'.did',.5*(diff9+diff10),.010 if main and stem in ('Z','choice') else None)
    n = native('I9')+native('I10')
    own = get('D9','I9')+get('D10','I10')
    b.ratio(f'H2.{age}.ownLoss',n-own,n,.20 if main else None)
    report('ownLoss.raw',.5*(n-own))
    if 'L9' in tags:
        b.ratio(f'H2.{age}.V9.share',native('V9'),native('I9'),.60 if main else None)
        report('V9.moreThanL9',native('V9')-native('L9'))
        report('L10.null',native('L10'))
        for key in ('I9','Z9','choice9','I10','acc'):
            report('L9-V9.'+key,get('L9',key)-get('V9',key),.001 if main and key=='Z9' else None)
            report('L10-V9.'+key,get('L10',key)-get('V9',key))
            report('L10-N.'+key,get('L10',key)-native(key))
            report('D9-V9.'+key,get('D9',key)-get('V9',key))
        total = native('I9')-get('D9','I9')
        report('N-D9.I9',total)
        b.ratio(f'H2.{age}.V9.removalShare',native('I9')-get('V9','I9'),total,.6 if main else None)
        report('V9.60contrast',native('I9')-get('V9','I9')-.6*total,0. if main else None)


def run(dev=False):
    data0 = data(dev)
    y = data0[2]
    rows=[]
    cols = None
    for i in range(1 if dev else COUNT):
        start = process_time()
        row = {}
        for age in (1024,2048,3072,4096,6144,8192):
            if (dev or i>=LATE) and age>4096:
                continue
            for tag in ('N','D9','D10','L9','V9','L10','R'):
                if tag=='R' and (age!=4096 or dev):
                    continue
                if (age>4096 and tag[0] in 'LV') or (age==1024 and tag!='N'):
                    continue
                if dev:
                    with np.load(SAVE/'split0.npz') as src:
                        w = unpack(src[f'{tag}{age}'][0],16,10)
                else:
                    w = weights(i,f'{tag}{age}')
                v,c = evaluate(w,data0)
                if tag=='N':
                    native = c
                if cols is None:
                    cols = tuple(v)
                    print('lesson columns',*cols,'changed broken fixed wrongToWrong')
                v['changed'] = np.sum(native!=c)
                v['broken'] = np.sum((native==y)&(c!=y))
                v['fixed'] = np.sum((native!=y)&(c==y))
                v['changedWrong'] = np.sum((native!=y)&(c!=y)&(native!=c))
                assert len(c)==len(y) and all(np.isfinite(list(v.values())))
                row[tag,age] = v
                stamp(f'lesson {i} {tag} {age} {digest(*w)} {digest(c)}',v.values())
        rows.append(row)
        print('lesson_cpu',i,process_time()-start)
    for age in (1024,2048,3072,4096) if dev else (1024,2048,3072,4096,6144,8192):
        summarize(rows,age)


if __name__=='__main__':
    run('dev' in sys.argv)
