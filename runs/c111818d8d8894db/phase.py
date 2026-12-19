"""Fourth stream. Transfer angles between doses or starts without changing the drive frequency."""
import csv
import time
import numpy as np
import torch

from coupled import simulate
from metrics import panel,evaluate
from pulse import B,T,CACHE,ROOT,read,digest,batch,kernel,waves,seed
from score import Study,fmt
from trials import trajectory,delta

AGE = 4096
DOSES = (.35,1.75)
CODES = ('self','other','common','neighbor')
THETA = 2*np.pi*np.arange(128)/128


def grid(b):
    lam = b['val'][0]
    k,peak,null,_ = waves(kernel(lam,AGE))
    return (np.outer(peak[k-1],np.cos(THETA))+np.outer(null[k-1],np.sin(THETA)))*np.sqrt(lam/B)


def prepare(lo,hi):
    curves,values = [],[]
    for i in range(lo,hi):
        b = read('bank',i,AGE)
        pot = (b['even'],b['cubic'],b['radius'])
        F = grid(b)
        curves.append(np.stack([simulate(b,AGE,d*F,pot)[-1,:,0] for d in DOSES]))
        values.append(b['val'][0])
    f = np.stack(curves)
    phase = np.stack([f.argmax(2),abs(f[:,:,:64]).argmin(2)],2)
    order = np.argsort(values)
    pair = order[np.argsort(order)^1] if hi-lo>1 else order
    best = (f.sum(0)-f).argmax(2)
    minimum = (abs(f).sum(0)-abs(f))[:,:,:64].argmin(2)
    common = np.stack([best,minimum],2)
    return dict(angles=np.stack([phase,phase[:,::-1],common,phase[pair]],axis=1),
                curves=f,neighbor=pair+lo,lam=np.array(values))


def measure(i,bank,angles,curves,partner):
    rng = torch.Generator().manual_seed(seed(i,8) if i>=0 else 1918801)
    inputs = [batch(rng) for _ in range(T)]
    q,s = bank['V'][:,0],bank['s']
    x,y = panel(i<0,True)
    trial = dict(seed=seed(i,0),partner=seed(int(partner),0))
    G = grid(bank)
    for j,code in enumerate(CODES):
        for k,dose in enumerate(DOSES):
            for arm,label in enumerate(('peak','null')):
                a = angles[j,k,arm]
                f = dose*G[:,a]
                np.testing.assert_allclose(f.sum(),0.,atol=1e-12)
                np.testing.assert_allclose(f@f,T*dose**2*bank['val'][0]/B)
                add = np.outer(f,q/s)
                w = np.stack([trajectory(inputs,AGE,bank['root'],1.,None,sign*add,False)[0][-1]
                              for sign in (1,-1)])
                u,v = (evaluate(z,x,y) for z in w)
                key=f'{code}.{k}.{label}'
                trial[key+'.theta'] = THETA[a]
                trial[key+'.pred'] = curves[k,a]
                trial[key+'.y'] = delta(w,s)@q
                trial[key+'.chg'] = (u.pred!=v.pred).mean()
                trial[key+'.acc'] = (u.acc+v.acc)/2
    return trial


def run(phase,lo=0,hi=128):
    t = time.process_time()
    cache=CACHE/f'phase_{lo}_{hi}.npz'
    if phase=='prep':
        design=prepare(lo,hi)
        np.savez(cache,**design)
        print('phase input digest',digest(design),'CPU',time.process_time()-t)
        return
    with np.load(cache) as f:
        design=dict(f)
    print('phase input digest',digest(design))
    rows=[]
    for i in range(lo,hi):
        b=read('bank',i,AGE)
        rows.append(measure(i,b,*(design[k][i-lo] for k in ('angles','curves','neighbor'))))
        if i==lo or (i+1)%16==0:
            print('phase through',i,'CPU s',time.process_time()-t,flush=True)
    dest=ROOT/'phase.tsv' if (lo,hi)==(0,128) else CACHE/f'phase_{lo}_{hi}.tsv'
    with dest.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    s=Study(rows)
    terms={}
    for code in CODES:
        for j,dose in enumerate(DOSES):
            peak,null=[code+f'.{j}.'+arm for arm in ('peak','null')]
            tup=(s.avg(peak+'.y')/dose,s.ab(null+'.y')/dose,s.avg(peak+'.chg')-s.avg(null+'.chg'))
            terms[code,j]=tup
            print(code,dose,'peak, |null|, peak and null disagreements',
                  *(fmt(x) for x in [tup[0]*dose,tup[1]*dose,s.avg(peak+'.chg'),s.avg(null+'.chg')]))
    for code in CODES[1:]:
        for j in (0,1,2):
            effect=[terms['self',i][j]-terms[code,i][j] for i in (0,1)]
            print('self minus',code,('peak/dose','|null|/dose','choice contrast')[j],
                  'equal weight',fmt(sum(effect)*.5),'individual',*map(fmt,effect))
    print('phase CPU s',time.process_time()-t)
