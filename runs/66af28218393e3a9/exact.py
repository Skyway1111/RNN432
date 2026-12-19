"""Independent posterior calculation by counting the ways a known rank can win."""
from fractions import Fraction
from itertools import combinations, permutations
from math import comb, factorial, lcm, sqrt


def posterior(known, m, total):
    """Unnormalized masses given decreasing observed quantiles in [0,total], m missing."""
    k = len(known)
    a, b, c = (*known, 0)[:3]
    fourth = known[3] if k>3 else 0
    d, big = total-a, 2*a-total
    native = [m*d*a**(m-1), b**m] + [0]*(k-2)
    # a is max: subtract third-to-fourth gap >= d by identity of the third.
    bad = 0
    if b-d > c:  # b, or one missing between c and b
        bad += m*(a-b)*(b-d)**(m-1) + (b-d)**m - c**m
    if c-d > fourth:  # c
        bad += (c-d)**m
    if m >= 2 and big > b:  # missing above b, one more above it
        bad += big**m - m*big*b**(m-1) + (m-1)*b**m
    # b is third: a known max, or the one higher unknown is max.
    z = [a**m-bad, b**m-max(a+b-total, c)**m]
    if a+b-total > c:
        z[1] += m*(a-b)*(a+b-total)**(m-1)
    if m >= 2:  # a is third: density of M at h is proportional to h-a.
        w = max(big, b)
        z[0] += (m-1)*(a**m-w**m) - m*big*(a**(m-1)-w**(m-1))
    if k >= 3:  # c is third
        z.extend([(c-d)**m if c-d>fourth else 0]+[0]*(k-3))
    return native, z


def chambers(k):
    # Only the spacing comparisons d vs a-b, b-c, c enter the posterior.
    return list(permutations(range(k+1)))


def compositions(total, k):
    for div in combinations(range(1, total+k+1), k):
        yield tuple(j-i for i, j in zip((0,)+div, div+(total+k+1,)))


def moments(n, k):
    """E ||posterior||² for N,Z and their inner product, exact rational."""
    if k == 0:
        return (Fraction(1, n),)*3
    if k == 1:
        a = Fraction((n-1)**2*2*factorial(2*n-4), factorial(2*n-1))
        return (a+(1-2*Fraction(1, n)+a)/(n-1),)*3
    if k == n:
        return Fraction(1), Fraction(1), Fraction(0)
    m = n-k
    degree = 2*m
    order = degree+k
    scale = lcm(*range(1, k+2))
    sums = [0]*3
    cells = chambers(k)
    for t in range(order+1):
        weight = (-1)**(order-t)*comb(order, t)
        total = (t+k+1)*scale
        mass = total**m
        for y in compositions(t, k):
            h = 0
            increments = []
            for j, v in enumerate(y):
                h += v*(scale//(k+1-j))
                increments.append(h)
            for perm in cells:
                a = total-increments[perm[0]]
                b = a-increments[perm[1]]
                known = (a, b) if k == 2 else (a, b, increments[perm[3]])
                p, q = posterior(known, m, total)
                pa, qa = mass-sum(p), mass-sum(q)
                assert min(*p, *q, pa, qa) >= 0
                for i, (v, w, a0, b0) in enumerate(((p,p,pa,pa),(q,q,qa,qa),(p,q,pa,qa))):
                    sums[i] += weight*(m*sum(x*z for x,z in zip(v, w)) + a0*b0)
    denom = m*scale**degree*len(cells)*factorial(order)
    return tuple(Fraction(x*factorial(k), denom) for x in sums)


def orders(n):
    # Conditional Gram at k is the sum of Gram contributions on its subsets.
    local = []
    for k in range(4):
        local.append(tuple(x-sum(comb(k,j)*v[i] for j,v in enumerate(local))
                           for i,x in enumerate(moments(n,k))))
    return [tuple(comb(n,k)*v for v in row) for k,row in enumerate(local)]


def small():
    p = orders(3)
    assert p[2] == (Fraction(3,10),Fraction(3,10),Fraction(-1,5))
    assert p[3] == (Fraction(4,15),Fraction(4,15),Fraction(-7,30))
    assert [sum(x) for x in zip(*p)] == [1,1,0]
    print('Exact n3 order checks passed')


def table():
    print('n k ||N_k||² ||Z_k||² <N_k,Z_k> cosine fraction ||Δ||²')
    anchors = {3:(-2/3,-.875),4:(-.27071755,-.63687835),
               5:(.07748388,-.63380456),10:(.44173362,-.39266273)}
    for n in range(3,11):
        p = orders(n)
        for k, (a,b,c) in enumerate(p[1:],1):
            r = float(c)/sqrt(float(a*b))
            print(n,k,a,b,c,f'{r:+.10f}',f'{float((a+b-2*c)/2):.10f}',flush=True)
            if k >= 2 and n in anchors:
                assert abs(r-anchors[n][k-2]) < 6e-9
            if k == 2:
                assert (c > 0) == (n >= 5)
            if k == 3:
                assert c < 0
        assert all(sum(v) <= 1 for v in list(zip(*p))[:2])
    print('Registered exact label checks passed')


if __name__ == '__main__':
    import sys
    small()
    if '--small' not in sys.argv:
        table()
