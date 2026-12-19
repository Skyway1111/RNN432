"""Condition on the first pulse realization, with both assignments integrated per start."""
import ctypes as ct
from functools import cache

import numpy as np
from scipy.special import expit

from az.native import F64, I32, INT, kernel
from common import HERE, TMP, B, BLOCK, WARM, END, rates, rng, tiny, starts, stack, take, save, load
from common import blocks, paired, supports, digest, time

ORDER = ['00','01','10','11']
CONTRAST = np.array([.5,-.5,-.5,.5])
TIMES = np.array([32,64,128,256,384,512,640,768,896,1024,1280,1536,1792,2048,2560,3072,4096,
                  6144,8192,12288,WARM,24576,END])


@cache
def radius():
    x, weight = np.polynomial.legendre.leggauss(128)
    r = 6*(1+x)
    mass = 6*weight*r*np.exp(-.5*r*r)
    y = np.arange(-4095,4096)/4096
    f = r*expit((y/(1-abs(y)))[:,None]*r)
    return np.vstack([[0.,0.], np.column_stack([f@mass, (f*f)@mass]), [np.sqrt(np.pi/2), 2.]])


@cache
def field():
    fn = kernel(HERE/'field.cpp', 'evolve', (INT,INT,INT,F64,F64,F64,INT,F64,F64,I32),
                '-march=native','-ffast-math','-fopenmp-simd')
    return fn


@cache
def schedule():
    t = np.arange(16384)
    lr = rates(t)
    return np.column_stack([1-.001*lr, lr/(1-.9**(t+1)), 1/np.sqrt(1-.999**(t+1))])


def population(w):
    fn = kernel(HERE/'field.cpp', 'population', (INT,F64,F64,F64),
                '-march=native','-ffast-math','-fopenmp-simd')
    out = np.zeros((len(w),2,10))
    fn(len(w),np.ascontiguousarray(w),radius(),out)
    return out


def impulse(sign, common=False):
    a, b = sign
    z = np.zeros((4,10))
    for l in range(4):
        i, j = divmod(l, 2)
        z[l,i] = a
        z[l,8+j] = b/np.sqrt(2)
        z[l,6+j] = z[l,8+j]*(1 if common else -1)
    return z


def metadata(lo, hi, stage=40):
    w = starts(lo,hi)
    seed = np.arange(lo,hi)
    sign = np.stack([rng(s,stage).choice([-1,1],size=2) for s in seed])
    both = ((w[:,:2]*(w[:,8:]-w[:,6:8]))>0).all(1)
    aligned = w[:,0]*w[:,1]>0
    return dict(seed=seed, start=w, sign=sign, conflict=both, aligned=aligned)


def initial(z, scale):
    noise = np.stack([impulse(a) for a in z['sign']])*scale
    return z['start'], noise


def integrate(w, noise, horizon=3072, block=16, move=0):
    assert horizon%64 == 0
    n, arms = noise.shape[:2]
    states = np.zeros((n,arms,3,10))
    states[:,:,0] = w[:,None]
    snaps = np.empty((n,arms,horizon//64,10))
    cross = np.zeros((n,arms,3,4),np.int32)
    field()(n*arms,horizon,block,radius(),schedule(),np.ascontiguousarray(noise),move,states,snaps,cross)
    np.testing.assert_array_equal(snaps[:,:,-1],states[:,:,0])
    assert np.isfinite(states).all() and np.isfinite(snaps).all()
    return snaps,cross


def signed_inputs(w):
    return np.sign(w[...,:2]).mean(-1)


def forecast(z, scale, block=16):
    w, noise = initial(z, scale)
    noise = np.concatenate([noise,np.zeros((len(w),1,10))],1)
    path, cross = integrate(w, noise, block=block)
    return dict(seed=z['seed'], pred=path, cross=cross)


def summarize(z, pred):
    w = pred['pred']
    print('forecast by horizon, signed switches and means overall / conflicts same & opposite')
    for t in (512,768,1024,1536,2048,3072):
        signs = signed_inputs(w[:,:4,t//64-1])
        d = (signs==0)@CONTRAST
        print(t,np.unique(d,return_counts=True), np.round([d.mean(),*[
            d[z['conflict']&(z['aligned']==a)].mean() for a in [True,False]]],3))


def test_field():
    z = metadata(1959800,1960000)
    start = z['start']
    mu, sq = population(start).transpose(1,0,2)
    assert np.all(sq>=mu**2)
    seed = z['seed'][0]
    print('cut sdev across starts g, median within batch SD; i,O',mu.std(0)[[0,8]],
          np.median(np.sqrt((sq-mu**2)/B),axis=0)[[0,8]])
    from audit import numpy_gradient
    errors = []
    for seed,w,m,s in zip(z['seed'][:8],start,mu,sq):
        x = rng(seed,49).standard_normal((2,131072))
        gradient = numpy_gradient(w,x)
        errors.append([(gradient.mean(0)-m), ((gradient**2).mean(0)-s)])
    print('field vs iid direct 8×131072 MAE, max abs',
          np.mean(abs(np.array(errors)),axis=(0,2)), np.max(abs(np.array(errors)),axis=(0,2)))
    for scale in (1.,3.,6.,12.,24.):
        tick = time.process_time()
        p = forecast(z,scale)
        print('scale',scale,'cpu',time.process_time()-tick)
        summarize(z,p)


if __name__ == '__main__':
    test_field()


@cache
def match():
    return kernel(HERE/'scale.cpp','match',(ct.c_void_p,INT,INT,INT,F64,I32,F64,F64,F64,F64,INT),
                  '-march=native','-ffast-math')


def apply(t, old, native, pulse, moment='both'):
    """Add pulse to first and/or second moment inputs at the same old state."""
    m = old[:,1]
    g = (native[:,1]-.9*m)/.1
    alt = native.copy()
    if moment=='square':
        alt[:,2] += .001*pulse**2
        return alt
    if moment!='v':
        alt[:,1] = .9*m+.1*(g+pulse)
    if moment!='m':
        alt[:,2] = .999*old[:,2]+.001*(g+pulse)**2
    alt[:,0] = (1-.001*rates(t))*old[:,0]-rates(t)*alt[:,1]/((1-.9**(t+1))*(
        np.sqrt(alt[:,2]/(1-.999**(t+1)))+1.e-8))
    return np.where((pulse!=0)[:,None,:],alt,native)


def sites(weights):
    return np.concatenate([weights[...,:2],weights[...,8:]-weights[...,6:8]],-1)


def trial(z, modes, scales, limit=WARM, stage=41, length=2048, late=1536, dense=False):
    gen = rng(z['seed'],stage)
    train = tiny._kernel()
    match_kernel = match()
    n = 4*len(modes)+1
    assert n <= 64 and limit%BLOCK==0 and length%BLOCK==0 and late%BLOCK==0
    state = np.zeros((n,3,10))
    state[:,0] = z['start']
    release = np.zeros((n,2),np.int32)
    output = np.empty((BLOCK,n,10))
    config = np.zeros((n,2),np.int32)
    pulses = np.zeros((n,10))
    delay = []
    shadow = np.zeros((n,4))
    last_control = 0
    for h, mode in enumerate(modes):
        sl = slice(h*4,h*4+4)
        pulses[sl] = scales[h]*impulse(z['sign'],mode=='common')
        if mode in ('length','layer'):
            config[sl,0] = np.arange(4)+4*modes.index('both')
            config[sl,1] = 1 if mode=='length' else 3
            last_control = max(last_control,length)
        if mode.startswith('move'):
            at = int(mode[4:])
            assert at%BLOCK==0 and at>0
            config[sl,1] = -at
            last_control = max(last_control,at)
        if mode=='late':
            delay.append(sl)
    old = state.copy()
    train(0,1,n,gen.standard_normal((2,B)),state,output,release)
    native = state.copy()
    for h, mode in enumerate(modes):
        if mode in ('length','layer','late'):
            continue
        sl = slice(h*4,h*4+4)
        state[sl] = apply(0,old[sl],native[sl],pulses[sl],mode)
        if mode.startswith('move'):
            shadow[sl] = state[sl][[1,0,3,2],2,6:]
    np.testing.assert_array_equal(state[:,0], old[:,0])
    cut = state.copy()
    err = np.zeros(1)
    change = np.zeros((n,3,4),np.int32)
    grid = np.empty((WARM//64 if dense else 0,4),np.int8)
    snap = np.empty((sum(TIMES<=limit),n,10))
    saved = []
    last = sites(state[:,0])>0
    for t in range(0,limit,BLOCK):
        begin = t+int(t==0)
        x = gen.standard_normal((BLOCK-int(t==0),2,B))
        if t==0:
            output[0] = state[:,0]
        if t==late and delay:
            cache = state.copy()
            if t<last_control:
                match_kernel(train,t,1,n,x,config,state,output,err,shadow,length)
            else:
                train(t,1,n,x[0],state,output,release)
            for sl in delay:
                state[sl] = apply(t,cache[sl],state[sl],pulses[sl])
            output[0] = state[:,0]
            begin += 1
            x = x[1:]
        if t < last_control:
            match_kernel(train,begin,len(x),n,x,config,state,output[begin-t:],err,shadow,length)
        else:
            train(begin,len(x),n,x,state,output[begin-t:],release)
        if dense and t<WARM:
            grid[t//64:(t+BLOCK)//64] = supports(output[63::64,:4])
        if t<WARM:
            u = sites(output)>0
            flips = u[1:]!=u[:-1]
            flips = np.concatenate([(u[0]!=last)[None],flips])
            i,h,j = np.nonzero(flips)
            for r,a,b in zip(i,h,j):
                change[a,0,b] = change[a,0,b] or t+r+1
                change[a,1,b] = t+r+1
                change[a,2,b] += 1
            last = u[-1]
        sel = (TIMES>t)&(TIMES<=t+BLOCK)
        if sel.any():
            snap[np.flatnonzero(sel)] = output[TIMES[sel]-t-1]
        if t+BLOCK==4096:
            earliest = change.copy()
        if t+BLOCK in (512,2048):
            saved.append(state.copy())
    assert err[0]<1.e-11 and np.isfinite(snap).all()
    np.testing.assert_array_equal(snap[-1],state[:,0])
    return dict(seed=z['seed'], cut=cut, saved=np.stack(saved), snaps=snap, change=earliest,
                total=change, grid=grid,
                norm_error=err[0])


def sample(meta,modes,scales,name,limit=WARM,stage=41,n=8,dense=False):
    tiny._kernel()
    match()
    rows = [take(meta,i) for i in range(len(meta['seed']))]
    run = lambda z: trial(z,modes,scales,limit,stage,dense=dense)
    z = blocks(str(name).split("/")[-1],run,rows,n)
    np.testing.assert_array_equal(meta['seed'],z['seed'])
    save(name,z)
    return z
