"""Supplementary clock investigation. First ten starts were development only."""
import resource
import sys
import time

import numpy as np
import torch as th

from pack import acquisition,load
from report import Results
from score import FIELDS,ordinary,panel,quartets,receiver,unpack
from spec import BASE,CACHE,FIRST,HERE,INDEX,RATES,SHORT,STEPS,TEST,digest
from train import Trainer,vector

FIRST_TEST = FIRST+10
ARMS = ('X','Y','P','Q','RA','AR')
GRID = [t for t in STEPS if t<=SHORT]
MEASURES = FIELDS[:-4]


def multiplier(t):
    return np.sqrt(1-.999**t)/(1-.9**t)


J = np.arange(1,SHORT+1)
RATIO = multiplier(J+BASE)/multiplier(J)
C = RATES['C'][:SHORT]
X = (C/RATIO).astype('f')
RATES_AUX = dict(X=X,Y=(C*RATIO).astype('f'),P=np.where(J<=64,X,C),Q=np.where(J<=64,C,X))


def check():
    print('Aged/fresh multiplier first, maximum, argmax, at 64, 1024 and 4096',
          RATIO[0],RATIO.max(),RATIO.argmax()+1,*RATIO[[63,1023,4095]])
    print('Overlay of bias correction only. Per-arm learning rate sums first 64, remaining, maximum.')
    for name,rates in dict(C=C,**RATES_AUX).items():
        print(name,rates[:64].sum(dtype=float),rates[64:].sum(dtype=float),rates.max())
    rng = np.random.default_rng(FIRST_TEST)
    m = rng.normal(size=SHORT)
    v = np.exp(rng.normal(size=SHORT))
    w = rng.normal(size=SHORT)

    def adam(t,rate,eps=1e-8,wd=.001):
        return (1-rate*wd)*w-rate/(1-.9**t)*m/(np.sqrt(v/(1-.999**t))+eps)

    # Correcting epsilon and decay as well makes the substitution exact. Training changes only lr.
    eps = 1e-8*np.sqrt((1-.999**J)/(1-.999**(J+BASE)))
    err = abs(adam(J,C.astype(float))-adam(J+BASE,C/RATIO,eps,.001*RATIO))
    print('Ideal scalar mapping maximum absolute discrepancy',err.max())
    assert err.max()<2e-14 and 6<RATIO.max()<7


def split(tr,seed):
    with np.load(CACHE/f'train{seed}.npz') as f:
        src = th.tensor(f['src'],device='cuda')
        xprobe = th.tensor(f['x'][:len(GRID)],device='cuda')
        old = f['w']
    aux = {k:th.tensor(r,device='cuda') for k,r in RATES_AUX.items()}
    w,log,length = {},{},{}
    for arm in ('A','R',*ARMS):
        source = {'X':'R','P':'R','Q':'R','Y':'F','RA':'R','AR':'A'}.get(arm,arm)
        mode = tr.branch(src,source+'C',seed)
        if arm in aux:
            tr.seq[:SHORT].copy_(aux[arm])
        elif arm in ('RA','AR'):
            mode = 'S'
            tr.goal[:SHORT].copy_(length[arm[1]])
        prev = 0
        obs,peaks = [],[]
        for i,t in enumerate(GRID):
            tr.advance(mode,t-prev)
            prev = t
            x,z,_ = tr.obs[mode]
            assert th.equal(x[::511],xprobe[i])
            obs.append(vector(tr.p))
            peaks.append(z.abs().max())
        assert tr.t.item()==SHORT
        assert all(s['step'].item()==SHORT+(0 if source=='F' else BASE) for s in tr.opt.state.values())
        w[arm] = th.stack(obs).cpu().numpy()
        assert np.isfinite(w[arm]).all()
        dist = tr.length[:SHORT].clone()
        err = abs(dist-tr.goal[:SHORT]) if mode=='S' else th.zeros_like(dist)
        steps = dist.double()
        log[arm] = np.array([[steps[:t].sum().item(),steps[:t].square().sum().item(),
                    steps[t-1].item(),err[:t].max().item(),p.item()] for t,p in zip(GRID,peaks,strict=True)])
        assert np.isfinite(log[arm]).all()
        if arm in ('A','R'):
            np.testing.assert_array_equal(w[arm],old[[INDEX[arm+'C',t] for t in GRID]])
            length[arm] = dist
        elif mode=='S':
            assert err.max().item()<1e-5
            assert abs(log[arm][-1,0]/log[arm[1]][-1,0]-1)<1e-5
    for arm,ref in [('P','X'),('Q','R')]:
        np.testing.assert_array_equal(w[arm][:4],w[ref][:4])
    return dict(w=np.stack([w[a] for a in ARMS]),log=np.stack([log[a] for a in ARMS]))


def gpu(op):
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    th.cuda.set_per_process_memory_fraction(min(.8,6*2**30/th.cuda.get_device_properties(0).total_memory))
    tr = Trainer()
    first,n = (FIRST,1) if op=='pilot' else map(int,sys.argv[2:])
    for seed in range(first,first+n):
        start = time.monotonic()
        data = split(tr,seed)
        path = CACHE/f'aux{seed}.npz'
        if op=='train':
            assert FIRST_TEST<=seed<FIRST+58 and not path.exists()
            np.savez(path,**data)
        elif op=='replay':
            with np.load(path) as f:
                for k,v in data.items():
                    np.testing.assert_array_equal(f[k],v)
            print('Clock replay all weights, probes, paths, peak logits')
        print('clock',seed,digest(data.values()),'A,R and P,Q prefixes exact, wall',round(time.monotonic()-start,3))
    print('RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'VRAM MiB',th.cuda.max_memory_reserved()/2**20)


def evaluate(n):
    sets = [panel(TEST+j,8192,32768) for j in (0,1)]
    w,logs,sig,values = [],[],[],[]
    raw = acquisition()
    for seed in range(FIRST_TEST,FIRST_TEST+n):
        start = time.process_time()
        with np.load(CACHE/f'aux{seed}.npz') as f:
            w.append(f['w'])
            logs.append(f['log'])
            sig.append(digest((w[-1],logs[-1])))
            assert sig[-1] in raw
        with np.load(CACHE/f'train{seed}.npz') as f:
            fixed = receiver(unpack(f['src'][0]))
        scores = np.empty((2,len(ARMS),len(GRID),len(MEASURES)))
        for j,(q,obs) in enumerate(sets):
            for a,k in np.ndindex(len(ARMS),len(GRID)):
                model = unpack(w[-1][a,k])
                scores[j,a,k] = quartets(model,q,fixed)+ordinary(model,obs)[0]
        values.append(scores)
        print(seed,digest((scores,)),'CPU',round(time.process_time()-start,3))
    out = dict(seeds=np.arange(FIRST_TEST,FIRST_TEST+n),w=np.stack(w),log=np.stack(logs),
               score=np.stack(values),arms=ARMS,steps=GRID,fields=MEASURES,hashes=sig)
    assert np.isfinite(out['score']).all()
    if n>1:
        np.savez_compressed(HERE/'clock.npz',**out)
    return out


def archive():
    with np.load(HERE/'clock.npz') as f:
        z = dict(f)
    np.testing.assert_array_equal(z['arms'],ARMS)
    np.testing.assert_array_equal(z['steps'],GRID)
    np.testing.assert_array_equal(z['fields'],MEASURES)
    for i,s in enumerate(z['hashes']):
        assert digest((z['w'][i],z['log'][i]))==s
    print('Clock acquisition hashes verified',len(z['seeds']))
    return z


def audit(aux):
    from audit import feed,model,recount
    net = model()
    for j in (0,1):
        total,error = 0,0.
        samples = feed(TEST+j)
        for i,a in np.ndindex(len(aux['seeds']),len(ARMS)):
            ref = recount(net,aux['w'][i,a,-1],samples)
            truth = aux['score'][i,j,a,-1]
            gap = max(abs(x.item()-truth[MEASURES.index(k)]) for k,x in ref.items())
            assert gap<1e-9
            error = max(error,gap)
            total += len(ref)
        print('Clock independent panel',j,'checks',total,'max error',error)


def report(z,aux):
    seeds = aux['seeds']
    positions = seeds-FIRST
    np.testing.assert_array_equal(z['seeds'][positions],seeds)
    r = Results({'seeds':seeds,'score':z['score'][positions],'log':z['log'][positions]})
    mean = aux['score'].mean(1)
    print('Clock held out',len(seeds),seeds[0],seeds[-1], 'A retained, R aged reset, F fresh reset, schedule C')
    print('X corrected R, Y amplified F, P corrected first 64 only, Q corrected after 64 only')
    print('RA reset matched to A paths, AR retained matched to R paths')
    print('arm t',*MEASURES,'path sumsq last max_error peak')
    for a,arm in enumerate(ARMS):
        for k,t in enumerate(GRID):
            print(arm,t,*[f'{x:.7g}' for x in np.r_[mean[:,a,k].mean(0),aux['log'][:,a,k].mean(0)]])
        if arm in ('RA','AR'):
            ref = r.log(arm[1]+'C',SHORT,'path')
            print('Maximum relative path error',arm,max(abs(aux['log'][:,a,-1,0]/ref-1)))
    print('Peak absolute logit and absolute norm error at logged times',aux['log'][...,-1].max(),aux['log'][...,-2].max())

    def get(a,f='R10',t=SHORT):
        if a in ('A','F','R'):
            return r.value(a+'C',t,f)
        return mean[:,ARMS.index(a),GRID.index(t),MEASURES.index(f)]

    def gap(a,b,f='R10',t=SHORT):
        return abs(get(a,f,t)-get(b,f,t))

    scale = r.log('RC',1,'path')/r.log('FC',1,'path')
    print('Observed first-step R/F length ratio min mean max',scale.min(),scale.mean(),scale.max())
    w0 = z['src'][positions,0].astype(float)
    for name,target in (('X','FC'),('Y','RC')):
        left = aux['w'][:,ARMS.index(name),0].astype(float)
        right = z['w'][positions,INDEX[target,1]].astype(float)
        err = np.linalg.norm(left-right,axis=1)/np.linalg.norm(right-w0,axis=1)
        print(name,'relative first displacement error vs',target,'mean and max',err.mean(),err.max())
    print('Clock tests, paired start intervals')
    r.show('|R-A|-|F-A| R10',gap('R','A')-gap('F','A'),'>',.015)
    r.show('F-R accuracy',get('F','acc')-get('R','acc'),'>',.01)
    for a,b,c in [('X','R','F'),('Y','F','R')]:
        for f in ('R10','acc'):
            r.show(f'|{a}-{b}|-|{a}-{c}| {f}',gap(a,b,f)-gap(a,c,f),'>',.015 if f=='R10' else 0)
    r.show('|R-A|-|RA-A| R10',gap('R','A')-gap('RA','A'),'>',.01)
    r.show('RA-R acc',get('RA','acc')-get('R','acc'),'>',.01)
    r.show('A-AR acc',get('A','acc')-get('AR','acc'),'>',.01)
    r.show('|Q-F|-|P-F| R10',gap('Q','F')-gap('P','F'),'>',.01)
    for t in (64,SHORT):
        for a,b in [('R','A'),('F','A'),('F','R'),('RA','A'),('AR','A'),('X','F'),('Y','R'),('P','F'),('Q','F')]:
            for f in ('R10','H','L','G','acc','ce'):
                r.show(f'{t} {a}-{b} {f}',get(a,f,t)-get(b,f,t))
                if f in ('R10','acc'):
                    r.show(f'{t} |{a}-{b}| {f}',gap(a,b,f,t))


if __name__=='__main__':
    op = sys.argv[1]
    if op=='check':
        check()
    elif op in ('pilot','train','replay'):
        gpu(op)
    elif op=='score':
        evaluate(int(sys.argv[2]))
    elif op=='audit':
        audit(archive())
    elif op=='report':
        check()
        report(load(),archive())
    else:
        raise SystemExit('Unknown mode')
