"""Check the observation and its symmetries on development weights only."""
import numpy as np
from probe import Panel, DEV, archive, unpack, PERFECT
from experiments.teaching import contrasts, energy, predict
from az.field import unpack as field_unpack


def check(i, f):
    p = Panel(5110000+i, 1024)
    row, (detector, dist, _) = p.measure(f, check=True)
    direct = 0.
    for v, mass in zip(p.last, p.mass):
        x = np.column_stack([p.p, np.tile(v,2)])
        j = predict(field_unpack(f,16,10), x)
        direct += np.mean(np.tile(mass,2)*contrasts(x)[np.arange(len(j)),j,-1])
    np.testing.assert_allclose(row['G'], direct, atol=1e-14)
    # Positive hidden changes of units and a permutation must leave every state coordinate fixed.
    rng = np.random.default_rng(5114000+i)
    order, s = rng.permutation(16), np.exp(rng.uniform(-2,2,16))
    a,r,o = unpack(f)
    edited = np.r_[s*a[order], (r[order][:,order]*s[:,None]/s).ravel(), (o[:,order]/s).ravel()]
    alt, (new, distance, _) = p.measure(edited)
    np.testing.assert_allclose(list(row.values()),list(alt.values()),atol=1e-11,rtol=1e-11)
    assert order[new]==detector
    np.testing.assert_allclose(dist,distance,atol=1e-11)
    return abs(direct-row['G']), max(abs(row[k]-alt[k]) for k in row)


if __name__ == '__main__':
    np.testing.assert_allclose(energy(9,1),PERFECT,atol=1e-14)
    ids = DEV[[0, 1, 20, 51]]
    weights = archive(ids,[0,3,6])
    errors = [check(i,f) for i,ws in zip(ids,weights) for f in ws]
    print('energy',PERFECT,'checks',len(errors),'max direct G, gauge errors',np.max(errors,0))
