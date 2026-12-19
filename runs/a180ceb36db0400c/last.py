"""Does the projection of a nonnegative last-position edit lower its score?"""
from time import process_time
import numpy as np
from evaluate import paired
from gauges import generate,values
from model import center,forward,lookup,norm2,orthogonal,sobol,weights
from products import fmt


def test(name,n,seed,first,k,bits):
    w = weights(name)
    start = process_time()
    x = np.random.default_rng(seed).normal(size=(n,10))
    f = forward(w,x)
    y = (-x).argsort(1)[:,1]
    c = np.maximum(np.sort(f,axis=1)[:,-3]-f[:,9],0)
    changed = f.copy()
    changed[:,9] += c
    np.testing.assert_allclose(np.sort(f,axis=1)[:,-2:],np.sort(changed,axis=1)[:,-2:],atol=1e-10)
    assert np.array_equal(f.argmax(1),changed.argmax(1))
    result = []
    for j in (0,1):
        raw = generate(w,sobol(10,bits,first+j),k)
        # Project the scalar increment itself as the last column.
        v = np.zeros((len(raw),10))
        v[:,9] = raw[:,40]
        inc = lookup(orthogonal(v,10,k),x)[1][:,9]
        tab = values(raw)
        g,h = [lookup(orthogonal(tab[key],10,k),x)[1] for key in ('raw','last')]
        q = g.copy()
        q[:,9] += inc
        np.testing.assert_allclose(center(q),h,rtol=1e-11,atol=1e-10)
        result.append((g,inc))
        print('scramble',first+j,'G',fmt(g.argmax(1)==y),'after',fmt(q.argmax(1)==y),
              'negative',fmt(inc<0),'old-contrast error',abs(center(q)-h).max())
    g,b = (np.mean(a,axis=0) for a in zip(*result))
    chosen = g.argmax(1)
    ok = (chosen==y).astype(float)
    at_last = chosen==9
    print('confirmation',name,seed,n,k,bits,'CPU',process_time()-start,
          'raw F',fmt(f.argmax(1)==y),'G',fmt(ok),'G last',fmt(at_last),
          'positive unprojected',fmt(c>0),'P2<0',fmt(b<0),
          'P2<0 if G last',fmt((b<0)&at_last,at_last))
    perf = {}
    for key,d in (('whole',b),('half',b/2),('negative',np.minimum(b,0)),
                  ('positive',np.maximum(b,0)),('abs',abs(b)),('opposite',-b)):
        new = g.copy()
        new[:,9] += d
        win = new.argmax(1)
        hit = (win==y).astype(float)
        exit_last = at_last&(win!=9)
        enter_last = ~at_last&(win==9)
        assert np.array_equal(exit_last|enter_last,win!=chosen)
        assert (d[exit_last]<0).all() and (d[enter_last]>0).all()
        if key in ('abs','opposite'):
            np.testing.assert_allclose(norm2(center(new-g)),.9*b*b,atol=1e-9)
        perf[key] = hit
        print('P2 adjustment',key,'accuracy',fmt(hit),'gain',paired(hit-ok),'last',fmt(win==9),
              'exit',paired(exit_last),'enter',fmt(enter_last),
              'net from exits',fmt(exit_last*(hit-ok)),'net from entries',fmt(enter_last*(hit-ok)))
    print('whole minus positive equal size',paired(perf['whole']-perf['abs']))


if __name__=='__main__':
    test('s2',65536,967250,964050,73,11)
