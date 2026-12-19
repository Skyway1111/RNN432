"""Exploratory estimates of actual decision switches without future states."""
import csv
import time

import numpy as np

from az import field
from design import WAVE_TESTS
from metrics import panel,evaluate
from pulse import D,N,AGES,ROOT, T, CACHE, seed, read, B
from score import Study,fmt

ARMS = ('FA','FN','Fcut','Fsham','FP','FQ','Ftune','Fzero')
RIVALS = ('gap','K','moment','sham')


def directional_logits(w,x,directions):
    wi,R,O = field.unpack(w,D,N)
    mats = [field.unpack(d,D,N) for d in directions]
    a,r,o = map(np.stack,zip(*mats))
    h = np.zeros((len(x),D))
    dh = np.zeros((len(directions),len(x),D))
    for token in x.T:
        dh = dh@R.T+h@r.swapaxes(1,2)+token[None,:,None]*a[:,None,:]
        h = np.maximum(0.,h@R.T+token[:,None]*wi)
        dh *= (h>0)[None]
    return h@O.T,dh@O.T+h@o.swapaxes(1,2)


def equal_count(ratio,n):
    return np.argsort(ratio,kind='stable').argsort()<n


def audit_one(i,age):
    b,p,r = (read(k,i,age) for k in ('bank','pred','trial'))
    s,q = b['s'],b['V'][:,0]
    m = s*b['root'][1]
    dirs = np.stack([q,b['U'][:,0],m/np.linalg.norm(m),b['sham']])
    dirs *= np.sign(dirs@q)[:,None]
    x,y = panel(i<0)
    scores,v = directional_logits(b['root'][0],x,s*dirs)
    ind = np.arange(len(x))
    old,next_ = np.argsort(-scores,axis=1,kind='stable')[:,:2].T
    gap = scores[ind,old]-scores[ind,next_]
    dv = v[:,ind,old]-v[:,ind,next_]
    ratio = np.divide(gap,abs(dv),out=np.full_like(dv,np.inf),where=(dv!=0))
    out = dict(age=age,seed=seed(i,0))
    lam = b['val'][0]
    for arm in ARMS:
        plus,minus = (evaluate(w,x,y) for w in r[arm][:,T-1])
        u,z = plus.pred,minus.pred
        diff = u!=z
        broken = diff&(u!=y)&(z!=y)
        out[arm+'.rate'] = diff.mean()
        out[arm+'.wrong'] = broken.mean()
        out[arm+'.ce'] = (plus.ce+minus.ce)/2
        if arm=='FN':
            out['ordinaryCE'] = plus.ce
        amp = p['FFisher'] if arm not in WAVE_TESTS else p['joint'][-1,WAVE_TESTS.index(arm)]
        target = ratio[0]<abs(amp)
        count = target.sum()
        options = dict(Q=(0,target,amp),gap=(0,equal_count(gap,count),amp),
                       linear=(0,ratio[0]<abs(p[arm+'y'][-1]),p[arm+'y'][-1]))
        for j,name in enumerate(('K','moment','sham'),1):
            options[name] = j,equal_count(ratio[j],count),amp
        for key,(j,ask,a) in options.items():
            # Compute a fully specified ordered pair before using either arm.
            pos = a*dv[j]>=0
            pp,pm = np.where(pos,old,next_),np.where(pos,next_,old)
            hit = ask&(u==pp)&(z==pm)
            ori = a*(v[j,ind,u]-v[j,ind,z])
            correct = .5+.5*np.sign(ori)
            label = arm+'.'+key
            out[label+'.hit'] = hit.mean()
            out[label+'.ask'] = ask.mean()
            out[label+'.ori'] = (correct*diff).mean()
            out[label+'.ordwrong'] = (correct*broken).mean()
            out[label+'.any'] = (diff&ask).mean()
        out[arm+'.lossQ'] = .5*lam*amp**2
        out[arm+'.lossH'] = .5*lam*p[arm+'y'][-1]**2
    dh = p['Fh'][::2]-p['Fh'][1::2]
    gain = (abs(dh).sum()**2-dh@dh)*lam/(2*np.pi)
    out['noise'] = gain*b['C']
    out['fisher'] = gain*lam/B
    out['known'] = out['FA.lossH']-out['FN.lossH']
    out['paired'] = out['FA.ce']-out['FN.ce']
    return out


def report(rows):
    for age in AGES:
        s = Study([r for r in rows if r['age']==age])
        a,d=s.avg,s.d
        print('CUT-ONLY PAIRS',age)
        for arm in ARMS:
            rate,wrong = a(arm+'.rate'),a(arm+'.wrong')
            print(arm,'actual rate',fmt(rate))
            f1s = {}
            for k in ('Q','linear',*RIVALS):
                code=arm+'.'+k
                hit,ask = a(code+'.hit'),a(code+'.ask')
                with np.errstate(divide='ignore',invalid='ignore'):
                    f1s[k] = 2*hit/(ask+rate)
                    print(k,'F1',fmt(f1s[k]),'prec',fmt(hit/ask),'recall',fmt(hit/rate),
                          'ask',fmt(ask),'any prec',fmt(a(code+'.any')/ask),
                          'ori',fmt(a(code+'.ori')/rate),'wrong ori',fmt(a(code+'.ordwrong')/wrong))
            if arm in WAVE_TESTS or arm=='FA':
                for key in RIVALS:
                    print('Q F1 minus',key,fmt(f1s['Q']-f1s[key]))
            if arm in WAVE_TESTS:
                truth = d[arm+'.ce']-d['ordinaryCE']
                s.compare(arm+' .5 λ joint²',truth,d[arm+'.lossQ'])
                if arm!='FQ':
                    s.compare(arm+' .5 λ linear²',truth,d[arm+'.lossH'])
        for code in ('noise','fisher','known'):
            s.compare('FA-FN '+code,d['paired'],d[code])
            s.line('FA-FN actual/forecast '+code,a('paired')/a(code))


def run(lo=0,hi=128):
    t = time.process_time()
    rows=[]
    for i in range(lo,hi):
        rows.extend(audit_one(i,age) for age in AGES)
        if i==lo or (i+1)%32==0:
            print('switches through',i,'CPU s',time.process_time()-t,flush=True)
    target = ROOT/'switches.tsv' if (lo,hi)==(0,128) else CACHE/f'switches_{lo}_{hi}.tsv'
    with target.open('w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    with np.errstate(divide='ignore',invalid='ignore'):
        report(rows)
    print('switches CPU s',time.process_time()-t)
