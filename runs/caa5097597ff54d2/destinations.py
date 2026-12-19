"""Forecast the actual index selected when the last token sets a record."""
import sys
from time import process_time

import numpy as np
from scipy.special import expit, ndtr, ndtri, softmax
from scipy.optimize import minimize

from probe import CACHE, DEV, archive, prefix, unpack
from forecast import PRED, cross_validate, load

FIT_N, HOLD_N = 2048, 8192
SIMPLE_H = ('persist', 'ageRank', 'gaps', 'logits')
FITS = ('gaps', 'logits', 'currentPair', 'local', 'progress', 'clock')
MODELS = SIMPLE_H[:2]+FITS
SEED_H = 5111000


def draw(i, n, seed=SEED_H):
    # Exchanging the last entry with the maximum leaves a uniform permutation below it.
    x = np.random.default_rng(seed+i).standard_normal((n, 10))
    row, j = np.arange(n), x.argmax(1)
    x[row, j], x[:, -1] = x[:, -1].copy(), x[row, j]
    order = (-x[:, :9]).argsort(1)
    order = np.column_stack([order, np.full(n, 9)])
    assert np.all(x.argmax(1)==9)
    return x, order


def choose(w, x, order):
    wi, _, wo = unpack(w)
    out = np.maximum(prefix(w,x[:, :-1])+x[:, -1:]*wi, 0) @ wo.T
    # Preserve the model's first-index tie convention before recoding.
    return (order == out.argmax(1)[:, None]).argmax(1)


def design(w, i, n, current, clock, context, seed=SEED_H):
    x, order = draw(i, n, seed)
    ids = np.arange(n)
    a, b, c = order[:, :3].T
    q = np.take_along_axis(x, order, axis=1)
    m, s, third = q[:, :3].T
    v = q[:, -1]
    radius = np.sqrt((x*x).mean(1))
    d1, d2, d3 = (v-m)/radius, (m-s)/radius, (s-third)/radius
    gaps = [d1,d2,d3,np.log(d1+.02),np.log(d2+.02),np.log(d3+.02),
            m/radius, a/8, b/8, abs(a-b)/8]
    wi, _, wo = unpack(w)
    state = prefix(w,x[:, :9])
    def score(z, last):
        raw = np.maximum(z + last[:, None]*wi, 0) @ wo.T
        return np.take_along_axis(raw, order, axis=1)/radius[:, None]
    y = score(state,v)
    sorted_index = (np.maximum(state + v[:, None]*wi, 0) @ wo.T).argmax(1)
    warm = (order == sorted_index[:, None]).argmax(1)
    wrong = y[:, 1:].argmax(1)+1
    u = np.column_stack([y[:,1], y[:,9], y[:,2:9].max(1)]) - y[:,:1]
    macros = [current[k] for k in ('G', 'acc', 'high','logscale')]
    simple = [*u.T, *np.tanh(u).T, warm==0, warm==1, warm==9,
              *(np.full(n, z) for z in macros)]
    # Per-example contrast available at warmup, fixed before seeing any future output.
    swap = x[:, :9].copy()
    swap[ids,a], swap[ids,b] = s,m
    state2 = prefix(w,swap)
    lo = ndtri(ndtr(s)/2)
    F = []
    for xx in (v,lo):
        diff = score(state,xx)-score(state2,xx)
        F.append((diff[:,0]-diff[:,1])/2)
    tied = score(state,m)
    detector, distance, hit = context
    off = (-state[:,detector]/wi[detector] - m)/radius if wi[detector] else np.zeros(n)
    scale = np.exp(current['logscale'])
    local = [F[0]/scale, F[1]/scale, (tied[:,9]-tied[:,0])/scale,
             np.clip(off,-2,2), abs(np.clip(off,-2,2)),
             distance[a,b], distance[a,c], hit[a,b], hit[a,c],
             *(np.full(n,current[k]) for k in ('swapcos','allcount','neg','Pthreshold'))]
    matrix = np.column_stack([*gaps,*simple,*local])
    # Conditional distribution over the seven less likely older choices is shared.
    alt = np.stack([(q[:,2:9]-s[:,None])/radius[:,None], y[:,2:9]-y[:,1:2],
                    np.broadcast_to(np.arange(7), (n,7))], axis=-1)
    return dict(base=matrix, alt=alt, warm=warm, wrong=wrong,
                widths=np.array([len(gaps),len(simple),len(local)]), clock=clock)


def predictors(data, t, method):
    g, l, _ = data['widths']
    base = data['base']
    if method == 'gaps':
        return base[..., :g]
    if method == 'logits':
        return base[..., :g+l]
    if method == 'currentPair':
        return np.concatenate([base[..., :g+l], base[..., g+l+7:g+l+9]], -1)
    if method == 'local':
        return base
    q = base if method=='clock' else base[..., :g+l]
    # Cross-fitted G and timing probabilities on development starts.
    pg, ptime = data['clock'][:, t].T
    timing = np.broadcast_to(ptime[:,None], base.shape[:2])
    reg = np.broadcast_to(pg[:,None], base.shape[:2])
    return np.concatenate([q, np.stack([reg,timing,reg*base[...,3],reg*base[...,4]],-1)],-1)


def binary(x, y):
    """Penalized Newton fit. Scale on the relevant development subset only."""
    m, s = x.mean(0), x.std(0)+1e-8
    a = np.column_stack([np.ones(len(x)), (x-m)/s])
    b = np.zeros(a.shape[1])
    penalty = np.diag(np.r_[0.,np.full(x.shape[1],len(x)*.002)])
    for _ in range(15):
        p = expit(a @ b)
        h = a.T @ (a*(p*(1-p))[:, None]) + penalty
        step = np.linalg.solve(h, a.T@(p-y)+penalty@b)
        b -= step
        if abs(step).max()<1e-8:
            break
    assert np.isfinite(b).all() and abs(step).max()<1e-6
    b[1:] /= s
    b[0] -= m @ b[1:]
    return b


def other(alt, y):
    keep = (y>=2)&(y<9)
    a = alt[keep]
    t = np.eye(7)[y[keep]-2]
    def fun(b):
        p = softmax(a @ b, axis=1)
        return (-(t*np.log(p+1e-300)).sum()+.5*b@b,
                np.einsum('ij,ijk->k', p-t, a)+b)
    fit = minimize(fun,np.zeros(3),jac=True,method='L-BFGS-B')
    assert fit.success
    return fit.x


def fit(data, future, methods=FITS):
    model = {}
    for t, y in enumerate(future.transpose(1,0,2)):
        model[f'prior{t}'] = np.bincount(y.ravel(),minlength=10)/y.size
        model[f'other{t}'] = other(data['alt'],y)
        for method in methods:
            x = predictors(data,t,method)
            # First wrong or right, then new maximum or earlier, then b or other.
            wrong = y!=0
            old = wrong & (y!=9)
            coefs = [binary(x.reshape(-1,x.shape[-1]), wrong.ravel()),
                     binary(x[wrong], y[wrong]==9), binary(x[old], y[old]==1)]
            model[f'{method}{t}'] = np.stack(coefs)
        print('destination logistic fits', t+1, 'CPU', round(process_time(), 2), flush=True)
    return model


def probabilities(data, model, t, method):
    warm = data['warm']
    shape = warm.shape+(10,)
    if method == 'persist':
        return np.eye(10)[warm]
    if method == 'ageRank':
        return np.broadcast_to(model[f'prior{t}'], shape)
    b = model[f'{method}{t}']
    x = predictors(data,t,method)
    p = expit(x @ b[:,1:].T + b[:,0])
    wrong, new, b_old = np.moveaxis(p,-1,0)

    if method=='gaps':
        prior = model[f'prior{t}'][2:9]
        alt = prior/prior.sum()
    else:
        alt = softmax(data['alt'] @ model[f'other{t}'], axis=-1)
    result = np.empty(shape)
    result[..., 0] = 1-wrong
    result[..., 9] = wrong*new
    result[..., 1] = wrong*(1-new)*b_old
    result[..., 2:9] = (wrong*(1-new)*(1-b_old))[..., None] * alt
    return result


def make(ids, ws, mode, n, seed=SEED_H):
    stage = 'develop' if mode=='develop' else 'start'
    obs, keys = load(stage)
    context = np.load(CACHE/f'{stage}.npz')
    if stage == 'develop':
        clock = cross_validate(obs,keys)[PRED]
    else:
        f = np.load(CACHE/'clock.npz')
        clock = f['forecast'][f['names'].tolist().index(PRED)]
    rows = []
    for i,w in zip(ids,ws):
        k = i if stage=='develop' else i-96
        extra = [context[key][k] for key in ('detector','dist','hit')]
        rows.append(design(w,i,n,dict(zip(keys,obs[k,0])),clock[k],extra,seed))
    d = {key:np.stack([row[key] for row in rows]) for key in rows[0]}
    d['widths'] = d['widths'][0]
    return d


def dest_truth(ids, ws, n, seed=SEED_H):
    rows = []
    for i,w in zip(ids,ws):
        x, order = draw(i,n,seed)
        rows.append([choose(v,x,order) for v in w])
    return np.asarray(rows,dtype='i1')


def check(mode):
    small = mode=='smoke'
    ids = DEV[:12] if small else DEV
    n = 512 if small else FIT_N
    ws = archive(ids,np.arange(7))
    data = make(ids,ws[:,0],'develop',n)
    y = dest_truth(ids,ws[:,1:],n)
    if mode == 'develop':
        np.savez(CACHE/'fits.npz',**fit(data,y))
        return
    cut = len(ids)*3//4
    train,test = [{k:(v[s] if k!='widths' else v) for k,v in data.items()}
                  for s in (slice(None,cut),slice(cut,None))]
    model = fit(train,y[:cut])
    for name in MODELS:
        full, errors = [], []
        for t in range(6):
            p = probabilities(test,model,t,name)
            np.testing.assert_allclose(p.sum(-1),1,atol=1e-12)
            truth = np.eye(10)[y[cut:,t]]
            full.append(((p-truth)**2).sum(-1).ravel())
            wrong = y[cut:,t]!=0
            p = p[...,1:][wrong].copy()
            if name=='persist':
                p = np.eye(9)[test['wrong'][wrong]-1]
            else:
                p /= p.sum(1,keepdims=True)
            errors.append(((p-truth[...,1:][wrong])**2).sum(1))
        print('development split',name,np.mean(np.concatenate(full)),np.mean(np.concatenate(errors)))


if __name__=='__main__':
    check(sys.argv[1])
