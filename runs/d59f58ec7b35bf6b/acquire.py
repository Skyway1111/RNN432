"""Acquisition. Freeze consumes only initialization. All actual suffixes follow the freeze."""
from hashlib import sha256
import sys
import time

import numpy as np

import engine as en
from cube import CACHE, L, H, initial, sector
from geometry import basis, direction, odd, paired

N, NG, NS, NV = 8192, 512, 1024, 512
TEACHER = {'P': 1, 'Q': -1, 'N': 2}
AGES = (256, 512, 1024, 2048, 4096, 8192)
SCALAR_AGES = (3, 256, 512, 1024, 1536, 2048, 4096, 8192)
ARMS = {'F': 1., 'D': 1., 'R': 1., 'X': 1., 'f': .25, 'G': 2.}
SPLITS = ('pp', 'mm', 'pm', 'mp', 'gg', '00', 'p0', 'm0', 'g0', 'gp', 'gm', '0p', '0m')
TILTS = (.25, -.25, .5, -.5, 2., -2., 4., -4.)
PULSE = 1e-7


def digest(arrays):
    h = sha256()
    for name in sorted(arrays):
        x = np.ascontiguousarray(arrays[name])
        assert np.isfinite(x).all(), name
        h.update(repr((name, x.shape, x.dtype.str)).encode())
        h.update(x)
    return h.hexdigest()


def save(path, **out):
    print('acquired', path.name, len(out), digest(out), sum(v.nbytes for v in out.values()), flush=True)
    np.savez(path, **out)


def noise(seeds, code, size):
    return np.stack([np.random.default_rng([int(seed), code]).standard_normal(size) for seed in seeds])


def block_forecast(w, target, end):
    v, e = en.state(w)
    en.run(v, e, end, target, block=16)
    return v[:, 0].copy()


def freeze(seeds):
    w = initial(seeds)
    b, _, _, _ = sector(w)
    u = w[b]
    out = dict(seeds=seeds, init=w, B=b)
    for name, part, block in [('common',0,16), ('constant',0,1024), ('coarse',0,64),
                              ('reject',4,16), ('gap',5,16), ('uniform',6,16)]:
        out[name] = en.forecast(u, block, part=part)
    key, d = en.select(u, out['common'])
    normals = np.stack([en.normal(u, np.full(len(u), j)) for j in range(16)], 1)
    dist = en.distances(u)
    near = (dist/np.linalg.norm(normals, axis=2)).argmin(1)
    out.update(key=key, raw=dist.argmin(1), near=near, F=d,
               D=normals[np.arange(len(u)), near], R=noise(seeds[b], 12, 32),
               X=normals[np.arange(len(u)), (key+4)%16])
    for name, dose in ARMS.items():
        for s in (1, -1):
            out[name+str(s)] = en.forecast(u, steer=512, dose=s*dose, normal=out[name if name in out else 'F'])
    for label, teacher in TEACHER.items():
        out['t'+label] = block_forecast(w, teacher, 256)
    return out


def train(w, stages=AGES, teacher=1, begin=0, **kw):
    v, e = en.state(w)
    out = {}
    for end in stages:
        en.run(v, e, end, teacher, begin, **kw)
        out[str(end)] = v[:, 0].copy()
        begin=end
    return out, e


def fixed(lock):
    out = {}
    for k, t in TEACHER.items():
        snaps, ev = train(lock['init'], teacher=t)
        out.update({k+age:w for age,w in snaps.items()})
        out[k+'ev'] = ev[lock['B']]
    return out


def steer(lock):
    out = {}
    u = lock['init'][lock['B']]
    for name, part in [('reject',4),('gap',5),('uniform',6)]:
        out[name] = en.forecast(u, block=1, part=part)
    for name, dose in ARMS.items():
        for sign in (1, -1):
            for label in ('PQN' if name=='F' else 'P'):
                arm = label+name+str(sign)
                snaps, ev = train(u, (256, 512, 1024, 8192), TEACHER[label], steer=512,
                                  dose=dose*sign, normal=lock[name if name in lock else 'F'])
                out[arm+'ev'] = ev
                out.update({arm+'_'+age:w for age,w in snaps.items()})
    return out


def factor_start(w):
    a, r, o = en.unpack(w)
    l, s, rt = np.linalg.svd(r)
    scale = np.linalg.norm(s, axis=1, keepdims=True)**.5
    return np.c_[a, scale*l[..., 0], scale*rt[:, 0], o.reshape(-1, 12)]


def factors(w):
    """Same norm as ordinary R. Closest rank-one orientation. Also train all W from it."""
    x = factor_start(w)
    out = {'start':x}
    for label, t in TEACHER.items():
        v = np.zeros((len(w),3,24))
        v[:, 0] = x
        en.factors(v, teacher=t)
        out[label+'rank'] = v[:, 0].copy()
        out[label+'free'] = train(en.expand(x), (8192,), t)[0]['8192']
    return out


def initialize_scalar(seeds, key):
    x, m = paired(seeds)
    if key=='uncentered':
        m *= 0
    if key=='anti':
        m *= -1
    if key=='random':
        signs = np.sign(noise(seeds, 13, 2))
        x[:, 5:] *= signs
    v = np.zeros((len(x), 3, 7))
    v[:, 0] = x
    if key in ('paired','random','uncentered','anti','opposite'):
        return v, m, 0
    v[:, 0, 5:] = 0.
    if key=='zero':
        return v, m, 0
    orient = np.sign(x[:, 1]-x[:, 2])
    # Artificial two-coordinate gradient at the zero-rate update. No change to any weight.
    amp = {'large':1e-3, 'tiny':1e-12}.get(key, PULSE)
    vec = {'reverse':[1,-1], 'both':[1,1], 'bothneg':[-1,-1], 'fixed':[-1,1]}.get(key, [-1,1])
    if key=='fixed':
        orient[:] = 1
    impulse = orient[:, None]*amp*vec
    v[:, 1, 3:5] = .1*impulse
    v[:, 2, 3:5] = .001*impulse**2
    return v, m, 1


SCALARS = ('paired','uncentered','anti','opposite','random','zero','pulse','reverse','both','bothneg',
           'fixed','large','tiny','pulseQ')


def scalar(seeds):
    out = {}
    for key in SCALARS:
        v, m, begin = initialize_scalar(seeds, key)
        for end in SCALAR_AGES:
            en.centered(v, m, end, -1 if key in ('opposite','pulseQ') else 1, begin)
            out[key+str(end)] = v[:, 0].copy()
            begin=end
    x = np.stack([np.random.default_rng([int(i),2]).uniform(-1, 1, 8) for i in seeds])
    v = np.zeros((len(x), 3, 8))
    v[:, 0] = x
    en.factors(v)
    out['freeodd'] = v[:, 0].copy()
    return out


def transfer(seeds, scalar_data):
    v, m, _ = initialize_scalar(seeds, 'pulse')
    base = en.expand(en.coords(v[:, 0], m))
    out = {}
    for cut in (256,512,1024,1536,2048,4096):
        x = scalar_data['pulse'+str(cut)]
        y = en.coords(x, m)
        w = en.expand(y)
        v.fill(0.)
        v[:, 0] = x
        en.centered(v, m, 8192, begin=cut)
        out['held'+str(cut)] = en.expand(en.coords(v[:, 0], m))
        f = np.zeros((len(x),3,24))
        f[:, 0] = np.c_[w[:, :4], y[:, [0,1,1,0]], y[:, 2:6], w[:, 20:]]
        en.factors(f, begin=cut)
        out['rank'+str(cut)] = en.expand(f[:, 0])
        for key, net in [('full',w), ('R',np.c_[w[:, :20],base[:, 20:]]), ('O',np.c_[base[:, :20],w[:, 20:]])]:
            out[key+str(cut)] = train(net, (8192,), begin=cut)[0]['8192']
    return out


def task(seeds, variant=False):
    q, m, r = basis(seeds)
    grid = np.tile([6/9, L, H], (len(m),1))
    if variant:
        z = np.stack([np.random.default_rng([int(seed), 25]).random(4) for seed in seeds])
        v = .55+.24*z[:, 0]
        low = .44+(np.minimum(.65,v-.05)-.44)*z[:, 1]
        high = np.maximum(.78,v+.05)
        high += (.96-high)*z[:, 2]
        mass = low+(high-low)*(.1+.8*z[:, 3])
        q[:, 8:12] *= (mass*(6/9)/m)[:, None]
        m = v*mass
        grid = np.column_stack((v,low,high))
    d = {key:direction(m,r,alpha) for key,alpha in [('p',1), ('m',-1), ('g',0)]}
    d['0'] = np.zeros_like(d['p'])
    d['k'] = odd(-r,np.ones_like(r))[:,:,None]*odd(np.full_like(r,-1.1),np.full_like(r,1.5))[:,None]
    d['n'] = direction(m,r,left=odd(1+m,1+r*m))
    d['x'] = direction(m,r,left=odd(np.ones_like(r),r))
    return q, m, r, grid, d


def channel(seeds, variant=False):
    q,m,r,grid,d = task(seeds,variant)
    out = {}
    arms = {key:(d[key[0]],d[key[1]]) for key in SPLITS+('kk','nn','xx','ppQ')}
    if not variant:
        for alpha in TILTS:
            a = direction(m,r,alpha)
            arms[f't{alpha}'] = (a, a)
    for key,(first,last) in arms.items():
        v = np.zeros((len(q),3,25))
        v[:, 0] = q
        begin = 0
        for end in (1,256,1024,2048,4096,8192):
            g = en.channel(v,first,end,-1 if key=='ppQ' else 1,begin,last,grid)
            if end==1:
                out[key+'_grad'] = g
            else:
                out[key+'_'+str(end)] = v[:, 0].copy()
            begin = end
    return out


def full(seeds):
    q, _, _ = basis(seeds)
    net = en.expand(q[:, :24])
    out = {}
    for key, t in TEACHER.items():
        obs, _ = train(net, teacher=t)
        out.update({key+age:w for age,w in obs.items()})
    for key, c in [('plus',1.5), ('flat',-1.), ('only',0.)]:
        alt = net.copy()
        alt[:, [21,22,29,30]] = [c,-c,-c,c]
        out[key] = train(alt, (8192,))[0]['8192']
    delta = noise(seeds, 14, 32)
    for sl in (slice(0,4), slice(4,20), slice(20,32)):
        delta[:, sl] *= np.linalg.norm(net[:, sl], axis=-1, keepdims=True)/np.linalg.norm(delta[:, sl], axis=-1, keepdims=True)
    for sigma in (.025,.125,.5):
        start = net+sigma*delta
        for key in ('P','Q'):
            out[key+str(sigma)] = train(start, (8192,), TEACHER[key])[0]['8192']
    return out


def gaussian(seeds,w,last):
    out = {k+str(age):np.empty_like(w) for k in TEACHER for age in (4096,8192,16384,32768,65536) if age<=last}
    for i,seed in enumerate(seeds):
        rng = np.random.default_rng([int(seed),4])
        v = en.state(np.repeat(w[i:i+1],3,0))[0]
        for j in range(0,last,1024):
            data = rng.standard_normal((1024,3,1024))
            for k, (label,t) in enumerate(TEACHER.items()):
                en.gaussian(v[k],data,t,j)
                key = label+str(j+1024)
                if key in out:
                    out[key][i] = v[k,0]
    return out


def job(which, root, small=0, chunk=0, count=16):
    root.mkdir(exist_ok=True, parents=True)
    ids = lambda start,n: np.arange(start,start+(small or n))
    kw = {}
    if which=='freeze':
        kw = freeze(ids(1980000,N) if not small else ids(1998000,N))
    elif which in ('fixed','steer','rank','normal'):
        lock = dict(np.load(root/'freeze.npz'))
        if which=='fixed':
            kw = fixed(lock)
        elif which=='steer':
            kw = steer(lock)
        elif which=='rank':
            kw = factors(lock['init'][:2048])
        else:
            bound = min(chunk+count, len(lock['seeds']), NG)
            assert chunk < bound and (bound<=128 or chunk>=128)
            kw = gaussian(lock['seeds'][chunk:bound], lock['init'][chunk:bound], 65536 if chunk<128 else 16384)
            which+=f'{chunk:03d}'
    elif which=='channel' or which=='full':
        seeds = ids(1998000 if small else 1989300,NS)
        kw = (channel if which=='channel' else full)(seeds)
    elif which=='variant':
        kw = channel(ids(1998000 if small else 1990400,NV),True)
    elif which=='scalar':
        kw = scalar(ids(1998000 if small else 1988200,NS))
    elif which=='transfer':
        kw = transfer(ids(1998000 if small else 1988200,NS), np.load(root/'scalar.npz'))
    else:
        raise KeyError(which)
    save(root/which, **kw)


if __name__=='__main__':
    mode, which, *args = sys.argv[1:]
    assert mode in ('pilot','held','replay')
    start = time.process_time()
    job(which,CACHE/mode,16 if mode=='pilot' else 0,*map(int,args))
    print('CPU',which,time.process_time()-start)
