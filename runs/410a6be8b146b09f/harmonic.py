"""Check the leading nonzero angular term and the conditional sign mechanism."""
import numpy as np

from az import field
from forecast import panel, R
from signs import PAIRS, integrate
from stats import agree, cosine, power

KAPPA = (2/np.pi)**1.5/3


def design(seed, n=10):
    x, y = panel(seed, n)
    # Use angular designs; integrate r analytically in both scores.
    u = x/np.linalg.norm(x,axis=1,keepdims=True)
    m = 2*np.sqrt(2/np.pi)
    fifth = u.prod(1,keepdims=True)*field.center(u*u)
    approx = (KAPPA/4)*(3*5*7*9*11/24)*fifth   # E[r] E[r^10]/E[r^5]
    return u, y, m, approx


def decompose(p, design):
    u, y, m, approx = design
    a, r, o = field.unpack(p, 4, 3)
    h1 = np.maximum(u[:, :1]*a,0)
    h2 = np.maximum(h1 @ r.T+u[:, 1:2]*a,0)
    offset, last = h2 @ r.T, u[:, 2:]*a
    live = offset+last>0
    f = abs(offset)<abs(last)

    def split(v):
        late = v.T @ h2/len(u)
        early = ((v @ r)*(h2>0)).T @ h1/len(u)
        return late.ravel(), early.ravel()

    grad = {}
    via = m*(o[y['P']]-o[y['Q']])*live
    grad['late'], grad['early'] = split(via)
    grad['paired'] = grad['late']+grad['early']
    grad['gate'] = sum(split(via*(2*f-1)))
    grad['degree5'] = sum(split((approx @ o)*live))
    # Direct conditional difference, without using the live half of each sign pair.
    b = (o[y['B']]-o[y['C']])*np.sign(u[:, 0]*u[:, 1])[:, None]
    grad['formula'] = sum(split(.5*m*b*np.sign(a)*f))
    grad['unscreened'] = sum(split(.5*m*b*np.sign(a)))
    for pair in PAIRS[:-1]:
        v = m*(o[y[pair[0]]]-o[y[pair[1]]])*live
        grad[pair] = sum(split(v))
        grad['gate'+pair] = sum(split(v*(2*f-1)))
    return grad, [f.mean(),(live & f).sum()/max(1,live.sum()),
                  ((via*f)**2).sum()/max(1e-30,(via*via).sum())]


def check_formula(seed=1647001):
    u,y,m,t = design(seed, 12)
    p = u.prod(1)
    iso = p[:,None]*field.center(u*u)
    delta = np.eye(3)[y['P']] - np.eye(3)[y['Q']]
    k = (iso*delta).sum(1).mean()*m*24/3  # angular times E[r^5]/3
    assert abs(k-KAPPA)<.002
    assert abs((delta*p[:,None]).mean(0)).max()<1e-13
    assert np.all((delta*t).sum(1)>0)
    assert (t.argmax(1)==y['P']).mean()==.5
    print('kappa exact and angular numerical, full degree5 energy / total, angular share',
          KAPPA,k, (2/np.pi)**3/24, np.mean((delta*t).sum(1))/(2*m))
    print('degree5 positive restricted margin fraction 1, top class P fraction .5')


def report(p, actual, boot):
    print('\nInitial recurrent force over all 64 starts, two angular designs 1650130/1, 1024×48 each')
    check_formula()
    panels = []
    for seed in (1650130,1650131):
        samples = design(seed)
        rows,count = zip(*(decompose(w, samples) for w in p))
        panels.append({k:np.stack([r[k] for r in rows]) for k in rows[0]})
        print('mean F over all, active, adjoint energy', *np.mean(count, 0))
    g = {k:.5*(panels[0][k]+panels[1][k]) for k in panels[0]}
    exact = integrate(p).gradient[:,R]
    print('max raw force change at k3 G, formula', *[
        abs(g['paired']-g[k]).max() for k in ('gate','formula')])
    for k in ('gate','formula'):
        np.testing.assert_allclose(g[k],g['paired'],rtol=0,atol=2e-13)
    for k in ('LD','NZ'):
        boot.line(k+' gate substitution rel RMS',boot.error(g['gate'+k],g[k]),computed=True)
    boot.line('fifth independent integration cosine',
              cosine(panels[0]['degree5'],panels[1]['degree5']))
    print('proxy mean_cosine_mean_sign_vs_exact pooled_rel_RMS_vs_exact Δ32sign Δ128sign Δ512sign')
    for k in ('exact','paired','degree5','unscreened','late','early','LD','NZ'):
        h = exact if k=='exact' else g[k]
        print(k,*np.round([cosine(h,exact).mean(),agree(h,exact).mean(),
              np.sqrt(power(h-exact).sum()/power(exact).sum()),
              *[agree(h,q).mean() for q in actual]],7))
    boot.line('degree5 cosine vs exact',cosine(g['degree5'],exact))
    boot.line('exact contrast norm',np.linalg.norm(exact,axis=1))
    boot.line('late and early use cosine',cosine(g['late'],g['early']))
    for k in ('late','early','unscreened','degree5'):
        boot.line(k+' pooled relative RMS',boot.error(g[k],exact),computed=True)
