"""Independent frequency-by-direction crossover, with a third native suffix stream."""
from hashlib import sha256
import csv
import time

import numpy as np
import torch

from design import contrasts,direct,flip,permute
from metrics import evaluate,panel,sign
from pulse import B,T,REC,CACHE,ROOT,read,save,digest,restore,seed,batch,frozen,kernel,waves
from score import Study,fmt,gt
from trials import trajectory,delta

AGE = 4096


def rows(i):
    rng = torch.Generator().manual_seed(1918800 if i<0 else seed(i,7))
    return [batch(rng) for _ in range(T)]


def design(i,b):
    lam,V,s = b['val'],b['V'],b['s']
    net = restore(b['root'],AGE)[0]
    G = frozen(net,rows(i))*s
    j = int(np.flatnonzero(lam<=.4*lam[0])[0])
    Q = V[:,[0,j]]
    h = kernel(lam,AGE)
    doses = np.linalg.norm(Q/s[:,None],axis=0)
    ratio = doses[0]/doses[1]
    options = [waves(h[:,k]) for k in (0,j)]
    out = dict(G=G,j=j,Q=Q,ratio=ratio,lam=lam[[0,j]],bins=np.array([v[0] for v in options]))
    for receiving in (0,1):
        q = Q[:,receiving]
        for wrong in (0,1):
            source = receiving^wrong
            k = options[source][0]
            signal = options[receiving][1][k-1]
            r = .25*np.sqrt(lam[0]/B)*np.outer(signal,q)
            idx = (0,j)[source]
            g = (h[::2,idx]-h[1::2,idx])*(contrasts(G)@q)
            tag = f'{receiving}{wrong}'
            out['S'+tag] = r
            out['N'+tag] = flip(g)
            if receiving:
                out['R'+tag] = r*ratio
    for name in arms():
        signs,add = args(out,name)
        f = direct(G,signs,add)
        out[name+'.forecast'] = (h*(f@V)).sum(0)@V.T
    return out


def arms():
    return [f'{kind}{i}{w}' for kind in 'SNR' for i in (0,1) for w in (0,1) if kind!='R' or i==1]


def args(d,name):
    return (d[name],None) if name[0]=='N' else (None,d[name])


def verify(d,b):
    s = b['s']
    for suffix in ('00','01','10','11'):
        rank = int(suffix[0])
        x = d['S'+suffix]
        np.testing.assert_allclose(x.sum(0),0.,atol=1e-13)
        np.testing.assert_allclose((x*x).sum()/T,d['lam'][0]/B/16)
        raw = d[('S' if not rank else 'R')+suffix]
        np.testing.assert_allclose(np.linalg.norm(raw/s),np.linalg.norm(d['S00']/s))
        order = d['N'+suffix]
        g = d['G']
        a = g[permute(order)]-g[permute(-order)]
        np.testing.assert_array_equal(abs(a[::2]),abs(g[::2]-g[1::2]))
        np.testing.assert_array_equal(a[::2],-a[1::2])


def trial(i,b,d):
    x,y = panel(i<0)
    s = b['s']
    inputs = rows(i)
    out = dict(seed=seed(i,0),stream=1918800 if i<0 else seed(i,7),rank=int(d['j'])+1,
               rateRatio=d['lam'][1]/d['lam'][0],rawRatio=d['ratio'],
               k0=d['bins'][0],k1=d['bins'][1])
    answers = {}
    for name in arms():
        index = int(name[1])
        signs,add = args(d,name)
        w = np.stack([trajectory(inputs,AGE,b['root'],1.,None if signs is None else side*signs,
                          None if add is None else side*add/s,False)[0][-1] for side in (1,-1)])
        z = delta(w,s)
        p = d[name+'.forecast']
        for j in (0,1):
            out[name+f'.y{j}'] = z@d['Q'][:,j]
            out[name+f'.p{j}'] = p@d['Q'][:,j]
        plus,minus = (evaluate(v,x,y) for v in w)
        oracle = evaluate(w[1]+2*p*s,x,y)
        hit = plus.pred!=minus.pred
        answers[name]=hit
        out[name+'.chg'] = hit.mean()
        out[name+'.ask'] = (oracle.pred!=minus.pred).mean()
        out[name+'.hit'] = (hit&(oracle.pred==plus.pred)).mean()
        out[name+'.wrong'] = (hit&(plus.pred!=y)&(minus.pred!=y)).mean()
        out[name+'.CE'] = (plus.ce+minus.ce)*.5
        out[name+'.acc'] = (plus.acc+minus.acc)*.5
        out[name+'.R'] = sign(z[REC],p[REC])
        out[name+'.z2'] = z@z
        out[name+'.err2'] = (z-p)@(z-p)
    for kind in ('N','S'):
        a,c = answers[kind+'00'],answers[kind+'10']
        out[kind+'.Jaccard'] = (a&c).sum()/(a|c).sum()
    return out


def run(phase,lo=0,hi=128):
    t = time.process_time()
    fp = sha256()
    results = []
    for i in range(lo,hi):
        b = read('bank',i,AGE)
        if phase=='prep':
            d = design(i,b)
            save('cross',i,AGE,d)
        else:
            d = read('cross',i,AGE)
            results.append(trial(i,b,d))
        fp.update(digest(d).encode())
        verify(d,b)
        if i==lo or (i+1)%32==0:
            print('cross',phase,i+1,'CPU s',time.process_time()-t,flush=True)
    print('cross input fingerprint',fp.hexdigest())
    if not results:
        return
    dest = ROOT/'cross.tsv' if (lo,hi)==(0,128) else CACHE/f'cross_{lo}_{hi}.tsv'
    with dest.open('w') as f:
        writer = csv.DictWriter(f,fieldnames=results[0].keys(),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    s = Study(results)
    a,ab,line = s.avg,s.ab,s.line
    print('k ties',sum(s.d['k0']==s.d['k1']),'ranks',np.unique(s.d['rank'],return_counts=True))
    line('lambda2/lambda1',a('rateRatio'))
    line('raw ratio',a('rawRatio'))
    for j in (0,1):
        target = f'.y{j}'
        for kind,threshold in [('S',1.8),('N',1.6)]:
            line(f'{kind}{j} own/other frequency',ab(f'{kind}{j}0'+target)/ab(f'{kind}{j}1'+target),gt(threshold))
        line(f'N{j} own/other direction',ab(f'N{j}0'+target)/ab(f'N{1-j}0'+target),gt(1.6))
    line('raw-matched second own/other frequency',ab('R10.y1')/ab('R11.y1'))
    print('Supplemental checks',dict(s.status))
    for name in arms():
        j = name[1]
        with np.errstate(divide='ignore',invalid='ignore'):
            s.compare(name,s.d[name+'.y'+j],s.d[name+'.p'+j])
        print(name,'other |y|',fmt(ab(name+'.y'+str(1-int(j)))),'R signs',fmt(a(name+'.R')),
              'z error',fmt(a(name+'.err2')/a(name+'.z2')),'choices',fmt(a(name+'.chg')),
              'conditional F1',fmt(2*a(name+'.hit')/(a(name+'.chg')+a(name+'.ask'))),
              'wrong',fmt(a(name+'.wrong')),'acc',fmt(a(name+'.acc')),'CE',fmt(a(name+'.CE')))
    for k in 'NS':
        line(k+' changed-set Jaccard',a(k+'.Jaccard'))
    print('cross trial CPU s',time.process_time()-t)
