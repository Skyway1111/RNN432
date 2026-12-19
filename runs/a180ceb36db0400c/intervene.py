"""Matched centered-logit edits. Apply the same precomputed pair table to every query."""
import numpy as np
from scipy.special import ndtr,ndtri
from forecast import contrast
from model import forward,lookup,norm2
from products import ce


def match(v,r):
    """Rescale v to r's row norm. If v is zero, use r itself."""
    sq = norm2(v)
    return np.where((sq>0)[:,None],v*np.sqrt(norm2(r)/np.where(sq>0,sq,1))[:,None],r)


def direction(x,r):
    v = np.zeros_like(x)
    rank = (-x).argsort(1)
    idx = np.arange(len(x))
    v[idx,rank[:,0]] = -1.
    v[idx,rank[:,1]] = 1.
    return match(v,r)


def choices(f,g,rank,loss=True):
    y = rank[:,1]
    a,b = f.argmax(1),g.argmax(1)
    r = f-g
    n = f.shape[1]
    ok = a==y
    wrong = ok & (b!=y)
    z = {'f':ok,'g':b==y,'max':b==rank[:,0],'flip':a!=b,'lost':wrong,
         'toMax':wrong&(b==rank[:,0]),'toThird':wrong&(b==rank[:,2]),
         'gained':~ok&(b==y),'opposite':(f+r).argmax(1)==y,
         'half':((f+g)/2).argmax(1)==y,'edit2':norm2(r),'logit2':norm2(f),
         'tieF':(f==f.max(1,keepdims=True)).sum(1)>1,
         'tieG':(g==g.max(1,keepdims=True)).sum(1)>1}
    rot = np.zeros(len(f))
    rotflip = np.zeros(len(f))
    crot = np.zeros(len(f))
    for shift in range(n):
        sham = f-np.roll(r,shift,axis=-1) if shift else g
        v = sham.argmax(1)
        rot += v==y
        rotflip += v!=a
        if loss:
            crot += ce(sham,y)
    z['rot'] = rot/n
    z['rotflip'] = rotflip/n
    if loss:
        z.update(Cf=ce(f,y),Cg=ce(g,y),Cr=crot/n,Copp=ce(f+r,y))
    return z


def donor(w,table,x,r,rank):
    n = x.shape[1]
    v = np.random.default_rng(967210+n).normal(size=x.shape)
    d = forward(w,v)-lookup(table,v)[1]
    aligned = np.empty_like(d)
    np.put_along_axis(aligned,rank,np.take_along_axis(d,(-v).argsort(1),1),1)
    return match(aligned,r),match(d,r),norm2(d)==0


def specificity(x,f,g,u,rank,table,w):
    r = f-g
    d,random,zero = donor(w,table,x,r,rank)
    y = rank[:,1]
    def acc(z):
        return z.argmax(1)==y
    return dict(P1=acc(u),pull2=acc(f-(g-u)),removeBias=acc(f-table[0]),noBias=acc(g-table[0]),
                noOrigin=acc(g-lookup(table,np.zeros((1,x.shape[1])))[1]),
                rankCut=acc(f-d),rankRestore=acc(g+d),donorCut=acc(f-random),zeroDonor=zero,
                oracle=acc(g+direction(x,r)), donorRestore=acc(g+random))


def forecast_scores(f,g,rank,delta,preds):
    # f,g and the forecast all in fixed RMS units.
    actual = contrast(g-f,rank)
    before = contrast(f,rank)
    out = {'zero':actual**2,'edit':actual,'dhat':preds['D']}
    out.update({k:(p-actual)**2 for k,p in preds.items()})
    out['pair0'] = (before>0)!=(before+actual>0)
    out['pairD'] = (before+preds['D']>0)!=(before+actual>0)
    out['pairRich'] = (before+preds['rich']>0)!=(before+actual>0)
    out['errFull'] = (f+delta).argmax(1)!=g.argmax(1)
    out['errFull0'] = f.argmax(1)!=g.argmax(1)
    out['restoreD'] = (g-delta).argmax(1)==rank[:,1]
    out['restoreNormD'] = (g+match(-delta,f-g)).argmax(1)==rank[:,1]
    out['normNullD'] = norm2(delta)==0
    return out


def scaled(f,g,u,r0,rank,table):
    y = rank[:,1]
    origin = lookup(table,np.zeros((1,f.shape[1])))[1]
    result = {}
    for key,model in (('G',g),('U',u),('offset',g-table[0]),('origin',g-origin),
                      ('norm',f-match(f-g,r0))):
        v = model.argmax(1)
        result[key] = v==y
        result[key+'M'] = v==rank[:,0]
    return result


def quartets(n,k,count):
    """Two paired prefix orientations by two independent suffix branches, H then L."""
    sets = []
    for seed in (966400+k,966500+k):
        gen = np.random.default_rng(seed)
        u = n-k
        p = gen.normal(size=(count,k))
        a,b = (-p).argsort(1)[:,:2].T
        i = np.arange(count)
        m,s = ndtr(p[i,a]),ndtr(p[i,b])
        q = p.copy()
        q[i,a],q[i,b] = p[i,b],p[i,a]
        lo,hi = gen.uniform(size=(2,count,u))
        lo *= s[:,None]
        hi *= m[:,None]
        hi[i,gen.integers(u,size=count)] = gen.uniform(m,1)
        low,high = ndtri(lo),ndtri(hi)
        x = np.array([np.c_[prefix,suffix] for prefix in (p,q) for suffix in (high,low)])
        target = np.array([a,b,b,a])
        assert np.isfinite(x).all() and np.array_equal((-x).argsort(2)[:,:,1],target)
        sets.append((x,target,np.minimum(u*(1-m)*m**(u-1),s**u)))
    return tuple(np.concatenate(v,axis=-1 if j==2 else 1) for j,v in enumerate(zip(*sets)))


def strict(z,target):
    val = np.take_along_axis(z,target[...,None],axis=-1)
    other = np.take_along_axis(z,target[[1,0,3,2],...,None],axis=-1)
    return ((z>=val).sum(-1)==1),(val>other)[...,0]


def reversal(f,g,target):
    n = f.shape[-1]
    f,g = f.reshape(*target.shape,n),g.reshape(*target.shape,n)
    r = f-g
    out = {}
    for key,z in (('F',f),('G',g),('opp',f+r),('half',(f+g)/2)):
        full,pair = strict(z,target)
        out[key] = full.all(0)
        out[key+'p'] = pair.all(0)
        if key in ('F','G'):
            out[key+'H'] = full[::2].mean(0)
            out[key+'L'] = full[1::2].mean(0)
    full,pair = map(np.array,zip(*(strict(f-np.roll(r,j,-1) if j else g,target) for j in range(n))))
    out['rot'] = full.all(1).mean(0)
    out['rotp'] = pair.all(1).mean(0)
    out['ind'] = full.mean(0).prod(0)
    out['indp'] = pair.mean(0).prod(0)
    return out
