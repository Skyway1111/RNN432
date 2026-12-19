"""Exact rational counterexamples to sufficiency of isolated positive pulses."""
import sys
from fractions import Fraction
from math import gcd,lcm
from time import process_time
from scipy.linalg import qr
from spec import *


def integers(x):
    pairs = [float(v).as_integer_ratio() for v in x.ravel()]
    den = max(q for _,q in pairs)
    return np.array([p*(den//q) for p,q in pairs],dtype=object).reshape(x.shape),den


def solve(a,b):
    """Fraction-free elimination on a tiny integer system."""
    n = len(b)
    m = np.column_stack([a,b]).tolist()
    prev = 1
    for k in range(n):
        j = next(j for j in range(k,n) if m[j][k])
        m[k],m[j] = m[j],m[k]
        for i in range(k+1,n):
            for l in range(k+1,n+1):
                x,r = divmod(m[i][l]*m[k][k]-m[i][k]*m[k][l],prev)
                assert r==0
                m[i][l] = x
            m[i][k] = 0
        prev = m[k][k]
    out = [0]*n
    for i in range(n-1,-1,-1):
        r = m[i][n]-sum(m[i][j]*out[j] for j in range(i+1,n))
        out[i] = Fraction(r,m[i][i])
    den = lcm(*(v.denominator for v in out))
    v = np.array([x.numerator*(den//x.denominator) for x in out],dtype=object)
    assert np.all(a@v==b*den)
    return v,den


def exact_edit(u,w,raw):
    """Keep seven coordinates fixed, solve nine equations, then check by integer multiplication."""
    order = qr(impulse.pulse(w)[1],pivoting=True)[2]
    ix,other = order[:9],order[9:]
    v,d = integers(raw)
    i,b = solve(u[:,ix],-u[:,other]@v[other])
    v *= b
    v[ix] = i
    e = d*b
    div = gcd(e,*v)
    v,e = v//div,e//div
    assert all(u@v==0)
    approx = np.array([a/e for a in v])
    return v,e,np.max(abs(approx-raw))


def run_one(p,c,raw,x):
    w = unpack(p)
    flat,d = integers(p)
    a,r,o = flat[:16],flat[16:272].reshape(16,16),flat[272:].reshape(10,16)
    unit = [a.clip(0)]
    for _ in range(9):
        unit.append((r@unit[-1]).clip(0))
    u = np.stack(unit)
    v,e,err = exact_edit(u[:-1],w,raw)
    delta = v*d
    # With common new denominator d*e, every recurrent pulse preactivation agrees exactly.
    for prev,nxt in zip(unit,unit[1:]):
        pre = r@prev
        z = pre*e
        z[c] += delta@prev
        assert all(z==pre*e) and all(z.clip(0)==nxt*e)
    seq,dx = integers(x)
    def predict(apply):
        scale = 1
        h = np.zeros(16,dtype=object)
        m = e if apply else 1
        for token in seq:
            z = (r@h + a*(token*scale))*m
            if apply:
                z[c] += delta@h
            h = z.clip(0)
            scale *= d*m
        logits = o@h
        i,j = logits.argsort()[-2:]
        gap = logits[j]-logits[i]
        assert gap>0
        return j,gap/(dx*scale*d)
    old,p0 = predict(False)
    new,p1 = predict(True)
    return old,new,p0,p1,err,e.bit_length()


def verify(count=COUNT):
    W = data(HERE/'ordinary.npz')['W']
    z = data(HERE/'nullspace.npz')
    rows = []
    for n in range(count):
        row = z['witness'][n]
        idx,y,base,actual,pred = row[:5].astype(int)
        c = int(z['c'][n])
        x = row[6:]
        assert idx>=0 and x.argsort()[-2]==y==base and base!=actual==pred
        values = run_one(W[n],c,z['edits'][n,0],x)
        old,new,before,after,err,bits = values
        assert base==old and actual==new
        rows.append(values)
        if n==0:
            print('first seed c row label before after margins, max coordinate rounding correction, denominator bits',
                  FIRST,c,idx,y,old,new,before,after,err,bits)
            print('x',x.tolist())
        if (n+1)%32==0:
            print('through',n,'CPU',round(process_time(),2))
    q = np.array(rows)
    print('certificates',len(q),'min exact winning margins before after',q[:,2:4].min(0),
          'max correction, denominator bits',q[:,4:].max(0))
    if count==COUNT:
        file = HERE/'certificate.npy'
        if file.exists():
            np.testing.assert_array_equal(q,np.load(file))
        else:
            np.save(file,q)


if __name__=='__main__':
    verify(*map(int,sys.argv[1:]))
