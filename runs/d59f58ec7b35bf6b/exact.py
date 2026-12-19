"""Strict 16 feasibility with integer halfplanes and a common first magnitude ratio."""
from fractions import Fraction
from math import gcd

LOW = ((0, 0, 1), (1, 0, 1), (1, 1, 1))
HIGH = ((0, 0, 1), (1, 1, 1), (0, 1, 1))
ZERO = (0, 0, 0)


def integer(w):
    fractions = [float(x).as_integer_ratio() for x in w]
    base = max(q for p, q in fractions)
    weights = [p*(base//q) for p, q in fractions]
    return base, weights[:4], [weights[i:i+4] for i in range(4, 20, 4)], weights[20:]


def multiply(a, b, c):
    return a*b[0]+c[0], a*b[1]+c[1], a*b[2]+c[2]


def affine(row, inputs, offset=ZERO):
    f = offset
    for a, x in zip(row, inputs):
        if x != ZERO:
            f = multiply(a, x, f)
    return f


def split(poly, f):
    """Return the two full-dimensional pieces. An identically zero gate is closed."""
    a, b, c = f
    side = [a*x+b*y+c*d for x, y, d in poly]
    if max(side) <= 0:
        return None, poly
    if min(side) >= 0:
        return poly, None
    left, right = [], []
    p, prev = poly[-1], side[-1]
    for q, val in zip(poly, side):
        if (prev < 0 < val) or (prev > 0 > val):
            x, y, d = tuple(val*z-prev*u for z, u in zip(p, q))
            h = gcd(x, y, d)*(1 if d > 0 else -1)
            pt = x//h, y//h, d//h
            left.append(pt)
            right.append(pt)
        if val >= 0:
            left.append(q)
        if val <= 0:
            right.append(q)
        p, prev = q, val
    return left, right


def gates(poly, rows):
    cells = [(poly, ())]
    for f in rows:
        new = []
        for p, active in cells:
            pos, neg = split(p, f)
            if pos:
                new.append((pos, active+(f,)))
            if neg:
                new.append((neg, active+(ZERO,)))
        cells = new
    return cells


def region(net, teacher, j, high, reverse=False):
    """j = position of the smaller prefix magnitude. v = smaller/larger, z = last/larger."""
    b, a, r, o = net
    first, second = ((1, 0, 0), (0, 0, 1))[::1 if j == 0 else -1]
    cells = [HIGH if high else LOW]
    signs = [(-1, -1), (1, 1), (-1, 1), (1, -1)]
    for s, t in signs[::-1 if reverse else 1]:
        h1 = tuple(multiply(max(0, s*w), first, ZERO) for w in a)
        pre2 = [affine(row, h1, multiply(t*w*b, second, ZERO)) for w, row in zip(a, r)]
        kept = []
        for poly in cells:
            for p, h2 in gates(poly, pre2):
                drive = [affine(row, h2) for row in r]
                cuts = [p]
                for u in ([1, -1] if reverse else [-1, 1]):
                    if teacher == 2:
                        want = ((t if j == 0 else s)*u < 0) if high else s*t > 0
                    else:
                        want = s*t*u*teacher*(-1 if high else 1) > 0
                    winner = j if want else 2
                    gaps = [[o[4*winner+i]-o[4*other+i] for i in range(4)]
                            for other in (2 if want else j, 1-j)]
                    rows = [(x, y+w*u*b*b, c) for w, (x, y, c) in zip(a, drive)]
                    next_cuts = []
                    for block in cuts:
                        for q, h3 in gates(block, rows):
                            for gap in gaps:
                                q, _ = split(q, affine(gap, h3))
                                if not q:
                                    break
                            if q:
                                next_cuts.append(q)
                    cuts = next_cuts
                kept.extend(cuts)
        cells = kept
        if not cells:
            break
    return cells


def interval(p):
    vs = [Fraction(x, d) for x, _, d in p]
    return min(vs), max(vs)


def interior(p, v):
    cuts = []
    for i, (x, y, d) in enumerate(p):
        x1, y1, d1 = p[i-1]
        a = Fraction(x, d)
        b = Fraction(x1, d1)
        if a != b and min(a, b) <= v <= max(a, b):
            cuts.append(((b-v)*Fraction(y, d)+(v-a)*Fraction(y1, d1))/(b-a))
    return (min(cuts)+max(cuts))/2


def witness(lo, hi):
    lows = [(interval(p), p) for p in lo]
    highs = [(interval(p), p) for p in hi]
    for (a, b), p in lows:
        for (c, d), q in highs:
            if max(a, c) < min(b, d):
                v = (max(a, c)+min(b, d))/2
                return v, interior(p, v), interior(q, v)
    return None


def search(w, teacher=1, j=0, reverse=False, full=False):
    net = integer(w)
    _, a, _, o = net
    if not full and teacher != 2:
        gap = [o[4*j+i]-o[8+i] for i in range(4)]
        if sum(x > 0 for x in gap) != 2 or sum(x < 0 for x in gap) != 2 or min(a)*max(a) >= 0:
            return False, False, None
    lo = region(net, teacher, j, False, reverse)
    hi = region(net, teacher, j, True, reverse) if lo or full else []
    return bool(lo), bool(hi), witness(lo, hi)


def certify(w, teacher, j, ratios):
    """Separate rational scalar recurrence, direct label by sorting the input triple."""
    v, l, h = ratios
    assert 0 < l < v < h < 1
    q = list(map(lambda x: Fraction(float(x)), w))
    margins = []
    for i in range(16):
        x = [v, Fraction(1)][::1 if j == 0 else -1]+[h if i & 8 else l]
        x = [t if (i >> k) & 1 else -t for k, t in enumerate(x)]
        order = sorted(range(3), key=lambda k: abs(x[k]))
        y = sorted(range(3), key=x.__getitem__)[1] if teacher == 2 else order[int(teacher*x[0]*x[1]*x[2]>0)]
        state = [0]*4
        for token in x:
            state = [max(0, token*q[k]+sum(q[4+4*k+r]*state[r] for r in range(4))) for k in range(4)]
        scores = [sum(q[20+4*k+r]*state[r] for r in range(4)) for k in range(3)]
        margins.append(scores[y]-max(scores[:y]+scores[y+1:]))
    assert min(margins) > 0
    return min(margins)
