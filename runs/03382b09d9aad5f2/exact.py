"""Independent checker. All weights, samples, shifts and dual multipliers are dyadic."""
from struct import pack, unpack



def dyadic(xs):
    nums = [float(x).as_integer_ratio() for x in xs]
    k = max(d.bit_length() for _, d in nums)-1
    return [x << (k+1-d.bit_length()) for x, d in nums], k


def mul(x, y):
    return sum(a*b for a, b in zip(x,y))


def static_coeffs(w, d=16):
    v, k = dyadic(w)
    r = [v[i:i+d] for i in range(d,len(v),d)]
    return v[:d], r[:d], r[d:], k


def at_precision(values, k):
    x, n = dyadic(values)
    assert k >= n
    return [j << (k-n) for j in x]


class Case:
    """No optimizer arrays or forward passes used as inputs to any proof."""
    def __init__(self, coeff, prefix, ends, labels):
        a, r, self.o, self.k = coeff
        self.d = len(a)
        self.labels = list(map(int, labels))
        x, q = dyadic([*prefix, *ends])
        p, h, l = x[:-2], x[-2], x[-1]
        b, c = sorted(range(len(p)), key=p.__getitem__)[-2:]
        assert h > p[c] > p[b] > l and [c,b,b,c] == self.labels
        self.signal = [int(v > 0)-int(v < 0) for v in a]
        def drive(xs):
            u = [0]*self.d
            for j, token in enumerate(xs):
                v = token << (j*self.k)
                u = [max(0, w*v+mul(row,u)) for w,row in zip(a,r)]
            return [mul(row,u) << 3 for row in r]
        y = p.copy()
        y[c], y[b] = y[b], y[c]
        pr, mr = drive(p), drive(y)
        self.delta = [abs(plus-minus) for plus,minus in zip(pr,mr)]
        k = self.k*len(p)+3
        hi, lo = h << k, l << k
        self.E = q+k+self.k
        self.den = 1 << (self.E+self.k)
        self.z = [[u+f*hi,u+f*lo,v+f*hi,v+f*lo] for f,u,v in zip(a,pr,mr)]
        self.opp = [j for j in self.labels for _ in range(len(self.o)-1)]
        self.rivals = [i for t in self.labels for i in range(len(self.o)) if i != t]
        self.pair = [i for i,v in enumerate(self.rivals) if v in (b,c)]
        self.base = self.margins([0]*self.d)
        self.coef = [i-j for i,j in zip(self.o[c], self.o[b])]
        self.d4 = sum(self.base[j] for j in self.pair)
        self.bottle = min(v if i in self.pair else 2*v for i,v in enumerate(self.base))
        self.t4 = self.d4-4*self.bottle

    def radius(self, spec):
        if isinstance(spec, int):
            return [v*spec//8 for v in self.delta]
        return at_precision(spec, self.E)

    def margins(self, t, divisor=1):
        m = []
        for row, target in zip(zip(*self.z), self.labels):
            h = [max(0, u*divisor+v) for u,v in zip(row,t)]
            scores = [mul(h, o) for o in self.o]
            m.extend(scores[target]-v for j,v in enumerate(scores) if j != target)
        return m

    def score(self, radius):
        """Exact bounds for D and nearest displacement maximizing D, ties toward smaller t."""
        t, capped, free = [], 0, 0
        for z,b,r in zip(self.z,self.coef,radius):
            p,q,u,v = z
            def val(x):
                return b*(max(0,p+x)-max(0,q+x)-max(0,u+x)+max(0,v+x))
            vals = [(val(0),0)]
            for x in (-p,-q,-u,-v):
                y = val(x)
                vals.append((y,x))
            free += max(y for y,_ in vals)
            pts = [(s,j) for s,j in vals if -r <= j <= r]
            pts.extend([(val(r),r),(val(-r),-r)])
            s,j = max(pts,key=lambda z:(z[0],-abs(z[1]),-z[1]))
            t.append(j)
            capped += s
        m = self.margins(t)
        assert self.d4 <= capped <= free and capped == sum(m[j] for j in self.pair)
        return capped, free, min(m), [v/r if r else 0. for v,r in zip(t,radius)]

    def shared(self, radius):
        """Exact feasibility on the common input-signed scalar through the box."""
        d = [u*r for u,r in zip(self.signal,radius)]
        pts = [(-1,1),(1,1)]
        for row, v in zip(self.z,d):
            if v:
                pts.extend(((-z if v > 0 else z),abs(v)) for z in row if abs(z) < abs(v))
        pts.sort(key=lambda p:p[0]/p[1])
        # Resolve any collisions in rounded sort keys by cross multiplication.
        for i in range(1,len(pts)):
            while i and pts[i][0]*pts[i-1][1] < pts[i-1][0]*pts[i][1]:
                pts[i-1], pts[i] = pts[i],pts[i-1]
                i -= 1
        a,b = pts[0]
        left = self.margins([-v for v in d])
        for c,e in pts[1:]:
            if c*b == a*e:
                continue
            right = self.margins([v*c for v in d],e)
            lo,ld,hi,hd = 0,1,1,0
            for p,q in zip(left,right):
                if p <= 0:
                    if q <= 0:
                        break
                    if -p*ld > q*lo:
                        lo,ld = -p,q
                elif q < 0 and p*hd < -q*hi:
                    hi,hd = p,-q
                if lo*hd >= ld*hi:
                    break
            else:
                # Positive mixture of scaled ends with t strictly between the bounds.
                t,u = lo+hi,ld+hd
                assert all(p*u+q*t > 0 for p,q in zip(left,right))
                return (a*u+c*t)/(b*u+e*t)
            left,a,b = right,c,e
        return None

    def direct(self, radius, fraction):
        """Strict lower witness from exact real-valued shift fraction_i * radius_i."""
        x,k = dyadic(fraction)
        q = 1 << k
        assert all(abs(i) <= q for i in x)
        m = self.margins([i*r for i,r in zip(x,radius)], q)
        return min(m)/(self.den*q)

    def bound(self, lo, hi, ind, w):
        """Upper support in integer arithmetic. Any nonnegative nonzero multiplier suffices."""
        y,_ = dyadic(w)
        assert min(y) >= 0 and sum(y) > 0
        k = len(self.o)-1
        terms = [(int(i)//k,self.o[self.opp[i]],self.o[self.rivals[i]],a) for i,a in zip(ind,y)]
        s = 0
        for j,(z,l,h) in enumerate(zip(self.z,lo,hi)):
            coef = [0]*4
            for c,x,v,a in terms:
                coef[c] += (x[j]-v[j])*a
            p,q,u,v = z
            a,b,c,d = coef
            def f(t):
                return a*max(0,p+t)+b*max(0,q+t)+c*max(0,u+t)+d*max(0,v+t)
            best = max(f(l),f(h))
            for t in z:
                if l < -t < h:
                    best = max(best,f(-t))
            s += best
        value = s/(self.den*sum(y))
        assert (value == 0.) == (s == 0)
        return value

    def check(self, radius, fp):
        """Read a complete witness tree. No optimistic use of an optimizer status."""
        def visit(lo, hi):
            kind = fp.read(1)[0]
            if kind == 0:
                return 1, min(self.base)/self.den, 0
            if kind == 1:
                q = unpack('<%dd'%self.d,fp.read(8*self.d))
                return 1,self.direct(radius,q),0
            if kind == 2:
                j,c = divmod(fp.read(1)[0],4)
                cut = -self.z[j][c]
                assert lo[j] <= cut <= hi[j]
                top,bot = hi.copy(),lo.copy()
                top[j] = bot[j] = cut
                a,x,n = visit(lo,top)
                b,y,m = visit(bot,hi)
                assert a == b == -1
                return -1,max(x,y),n+m
            if kind == 3:
                return 0,0.,0
            n = kind-3
            ind = list(fp.read(n))
            w = unpack('<%dd'%n,fp.read(8*n))
            return -1,self.bound(lo,hi,ind,w),1
        result = visit([-r for r in radius],radius)
        sign, value, _ = result
        assert (sign == 1 and value > 0) or (sign == -1 and value <= 0) or sign == 0
        return result


def yes(t):
    return b'\x01'+pack('<%dd'%len(t),*t)


def no(ind,y):
    return bytes([len(ind)+3,*map(int,ind)])+pack('<%dd'%len(y),*y)
