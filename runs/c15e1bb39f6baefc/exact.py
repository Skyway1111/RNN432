"""Integer checks of the reflections and an independent conditional integral."""
from collections import Counter
from itertools import combinations, permutations
from math import comb, factorial

from scipy.integrate import quad


def grid(n, end):
    """Enumerate positive spacings with fixed total. Delete reflection ties only on the relevant check."""
    freq, native, alt = Counter(), Counter(), Counter()
    cond = Counter()
    ties = total = comparisons = stale = 0
    for asc in combinations(range(1, end), n):
        x = asc[::-1]
        m, s, t = x[:3]
        v = x[3] if n > 3 else 0
        a, d = end - m, t - v
        z = 0 if a > d else 2
        if n >= 5:
            e = v - x[4]
            # Reflection of V: check on fixed top three and every lower position.
            freq[x[:3] + x[4:], z] += 1
            freq[x[:3] + x[4:], 0 if a > e else 2] -= 1
            if len({a, d, e}) == 3:
                comparisons += 1
                stale += (a > d) != (a > e)
        if a == d:
            ties += 1
            continue
        total += 1
        native[s] += 1
        alt[x[z]] += 1
        c = 2-z
        flip = list(x)
        flip[c] = end+v-x[c]
        order = sorted(range(n), key=flip.__getitem__, reverse=True)
        assert order[1] == z and order[2-c] == c
        assert flip[c] > v and flip[c] < end
        zz = 0 if end - flip[order[0]] > flip[order[2]] - v else 2
        assert order[zz] == 1
        # Exact pairwise hinge scores, all target ranks.
        hinge = [2*sum(max(0, w-u) for w in x) for u in x]
        for rank, u in enumerate(x):
            loss = [(2*rank+1)*w+h for w, h in zip(x, hinge)]
            assert loss[rank] == min(loss) and loss.count(loss[rank]) == 1
            if rank == 1:
                assert loss[z]-loss[1] == abs(s-x[z])
        if n <= 5:
            for p in permutations(range(n)):
                for i, j in enumerate(p):
                    cond[i, x[j], p.index(1)] += 1
                    cond[i, x[j], p.index(z)] -= 1
        if n == 3:
            assert abs(2*x[z]-end) < abs(2*x[c]-end)
    assert total+ties == comb(end-1, n) and native == alt
    assert all(v == 0 for v in cond.values()) and all(v == 0 for v in freq.values())
    assert 3*stale == comparisons
    print('integer', n, 'end', end, 'strict sets', total, 'removed exterior ties', ties,
          'position permutations', total*factorial(n) if cond else 'via symmetry',
          'conditional errors', 0, 'V-flip disagreement', stale, '/', comparisons)


def fixed(u):
    """Integrate both other unsorted iid normalized values for focal quantile u."""
    # Focal value is first when x,y < u. Need min(x,y)<1−u.
    first = quad(lambda x: u if x < 1-u else 1-u, 0, u, points=[1-u])[0]
    # Focal value is third when x,y > u. Need max(x,y)>1−u.
    third = quad(lambda x: 1-u if x > 1-u else u, u, 1, points=[1-u])[0]
    return first+third


def conditional(n, u):
    if n == 3:
        return fixed(u)
    # Third highest of other n−1 values is V whenever focal is in top three.
    v0 = 2*u-1
    return quad(lambda v: (n-1)*comb(n-2, 2)*v**(n-4)*(1-v)**2*fixed((u-v)/(1-v)),
                0, u, points=[v0], epsabs=1e-13)[0]


if __name__ == '__main__':
    for n, end in [(3, 20), (4, 13), (5, 12), (10, 18)]:
        grid(n, end)
    for n in (3, 4, 5, 10, 16):
        err = max(abs(conditional(n, u)-(n-1)*(1-u)*u**(n-2)) for u in (j/32 for j in range(33)))
        assert err < 1e-12
        print('integrated conditional', n, '33 values max error', err)
