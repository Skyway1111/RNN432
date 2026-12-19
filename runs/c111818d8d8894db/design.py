"""Waveforms, within-pair batch orders and counterfactual weight forecasts."""
import numpy as np
from az import response
from coupled import simulate, potential
from pulse import D, WIDTH, B, T, path, kernel, waves

# Frozen on 12 development starts before acquiring held prefixes.
COMMON = {2048: 6.239697969100734, 4096: 11.06650397693805}
RATES = {'F': 1., 'H': .5}
SIGNS = (1, -1)
# Fixed response rivals calibrated with calibrate.py.
FIXED = {2048: (-.5425201914016423,.925), 4096: (-.9671768871654906,.895)}
WAVE_TESTS = ('FP','FQ','Fsmall','Fbig','Ftune','Fzero','Ffixed','Ffixed0','Fgain','Fgain0')


def prepare(b, i, age):
    lam = b['val'][0]
    pot = potential(b,i,age)
    b.update(even=pot[0],cubic=pot[1],radius=pot[2])
    k,peak,null,_ = waves(kernel(lam,age))
    theta = np.arange(128)*(2*np.pi/128)
    a = peak[k-1]
    c = null[k-1]
    f = np.outer(a,np.cos(theta))+np.outer(c,np.sin(theta))
    force = f*np.sqrt(lam/B)
    grid = simulate(b,age,force,pot)[-1,:,0]
    b['tune'] = f[:,np.argmax(grid)]
    b['zero'] = f[:,np.argmin(abs(grid[:64]))]
    for label,angle in [('fixed',FIXED[age][0]),('gain',None)]:
        if angle is None:
            h = kernel(lam*FIXED[age][1],age)
            angle = np.arctan2(h@c,h@a)
        b[label] = a*np.cos(angle)+c*np.sin(angle)
        b[label+'0'] = -a*np.sin(angle)+c*np.cos(angle)
    return b


def nonlinear(b,age,out):
    q = b['V'][:,0]
    f = np.stack([out[key+'dose']@q for key in WAVE_TESTS],1)
    out['scalar'] = path(b['val'][0]*FIXED[age][1],f,age)
    pot = b['even'],b['cubic'],b['radius']
    for code,args in [('joint',(1,1,1)),('vonly',(1,0,0)),('nox',(1,0,1)),
                      ('nov',(0,1,1)),('nocubic',(1,1,0)),('neither',(0,0,1))]:
        z = simulate(b,age,f,pot,*args)
        out[code] = z[:,:,0]
        if code=='joint':
            h = b['even'][1:]
            out['mid'] = z[:,:,1:]@(h/np.linalg.norm(h))
            out['ortho'] = z[-1,:,1:]@b['V'][:,1:].T



def balance(d):
    """Greedy number partition minimizing the predicted terminal projection."""
    out = np.ones(len(d))
    total = 0.
    for j in np.argsort(-abs(d)):
        if d[j]*total > 0:
            out[j] = -1.
        total += out[j]*d[j]
    return out


def contrasts(G):
    return .5*(G[::2]-G[1::2])


def expand(signs):
    return (np.asarray(signs)[:, None]*[1, -1]).ravel()


def permute(signs):
    return 2*np.repeat(np.arange(T//2), 2)+(expand(signs) < 0)


def flip(d):
    return np.where(d < 0, -1., 1.)


def transfer(lam, V, f, age, rate):
    return path(lam, f@V, age, rate)@V.T


def forecasts(b, age, rate, f):
    """Position relative to midpoint, scaled metric. Includes top coordinate and rivals."""
    val, V, kval, U = (b[k] for k in ('val','V','kval','U'))
    q = V[:,0]
    a = COMMON[age]/response.rates(D, age, 1)[0]
    return dict(H=transfer(val,V,f,age,rate), K=transfer(kval,U,f,age,rate),
                diag=path((V*V)@val,f,age,rate), none=path(0.,f,age,rate),
                common=path(a,f@q,age,rate)[:,None]*q,
                top=path(val[0],f@q,age,rate)[:,None]*q)


def center(b, age, rate, G):
    """Blind actual endpoint from frozen gradients, initial momentum and decay."""
    w,m,_ = b['root']
    val,V,s = b['val'], b['V'], b['s']
    u,z = (m*s)@V, 0.
    pos = (w/s)@V
    for t, eta in enumerate(response.rates(D,age,T)*rate,1):
        u = .9*u+.1*(G[t-1]@V+val*z)
        z = z-eta*(u/(1-.9**(age+t))+.001*(pos+z))
    return w+(z@V.T)*s


def make(b, age, repeat=False):
    """Map pair names to (relative LR, first permutation signs, additive scaled gradient)."""
    lam = b['val'][0]
    q = b['V'][:,0]
    G = b['G2' if repeat else 'G']
    g = contrasts(G)
    eta = response.rates(D,age,1)[0]
    hs = {key:kernel(lam,age,rate) for key,rate in RATES.items()}
    wavesets = {key:waves(h) for key,h in hs.items()}
    runs = {}
    for key,rate in RATES.items():
        k, peak, null, _ = wavesets[key]
        wrong = 'H' if key == 'F' else 'F'
        j = wavesets[wrong][0]
        def wave(code, f, direction=q, factor=1.):
            runs[key+code] = rate, None, f[:,None]*direction*(factor*np.sqrt(lam/B))
        wave('P', peak[k-1])
        if not repeat or key == 'F':
            wave('Q', null[k-1])
            wave('X', peak[j-1])
        if not repeat:
            wave('Y', null[j-1])
        if key == 'F' and not repeat:
            wave('L', peak[0])
            wave('Z', peak[-1])
            wave('R', peak[k-1], b['sham'])
            wave('small', peak[k-1], factor=.25)
            wave('big', peak[k-1], factor=2.)
            for label in ('tune','zero','fixed','fixed0','gain','gain0'):
                wave(label,b[label])
            if age == 4096:
                for l in range(1,T//2):
                    wave(f'p{l}', peak[l-1])
                    wave(f'q{l}', null[l-1])

        def pair(code, signs, add=None):
            runs[key+code] = rate, signs, add
        def d(h, direction=q):
            return (h[::2]-h[1::2])*(g@direction)
        align = flip(d(hs[key]))
        pair('A', align)
        pair('W', flip(d(hs[wrong])))
        pair('N', np.ones(T//2))
        if not repeat or key=='F':
            pair('B', balance(d(hs[key])))
        if not repeat:
            pair('C', flip(d(kernel(COMMON[age]/eta,age,rate))))
            pair('I', flip(d(kernel(0.,age,rate))))
        if key == 'F':
            # Preserve every ordinary gradient. Cancel only the frozen projected
            # direct contrast, or spend the same per-coordinate dose elsewhere.
            load = -expand(align*(g@q))[:, None]
            pair('cut', align, load*q)
            pair('sham', align, load*b['sham'])
            if not repeat:
                uq = b['U'][:,0]*np.sign(b['U'][:,0]@q)
                pair('K', flip(d(kernel(b['kval'][0],age,rate),uq)))
                m = b['root'][1]*b['s']
                pair('M', flip(d(hs[key],m*np.sign(m@q))))
    return runs


def direct(G, signs, add):
    f = np.zeros_like(G)
    if signs is not None:
        f += expand(signs)[:,None]*np.repeat(contrasts(G),2,axis=0)
    if add is not None:
        f += add
    return f


def predict(b, age, repeat=False):
    G = b['G2' if repeat else 'G']
    q, lam = b['V'][:,0], b['val'][0]
    out = {}
    for key,rate in RATES.items():
        h = kernel(lam,age,rate)
        out[key+'h'] = h
        out[key+'k'] = waves(h)[0]
        out[key+'E'] = abs(h[::2]-h[1::2]).sum()*np.sqrt(b['C']/np.pi)
        out[key+'Fisher'] = abs(h[::2]-h[1::2]).sum()*np.sqrt(lam/(np.pi*B))
        out[key+'center'] = center(b,age,rate,G)
        out[key+'amid'] = center(b,age,rate,np.repeat(G.reshape(-1,2,WIDTH).mean(1),2,axis=0))
    for name,(rate,signs,add) in make(b,age,repeat).items():
        f = direct(G, signs, add)
        out[name+'y'] = path(lam,f@q,age,rate)
        if signs is not None:
            out[name+'order'] = signs
        if add is not None:
            out[name+'dose'] = add
        if name in ('FP','FQ','FX','FY','HP','HQ','HX','HY','FA','HA','FB','FN','FR','Fcut','Fsham'):
            preds = forecasts(b,age,rate,f)
            for k,p in preds.items():
                out[name+'_'+k] = p
    if not repeat:
        nonlinear(b,age,out)
    return out
