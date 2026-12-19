"""Exact coefficients for the additive log-loss floor when u divides n-1."""
from fractions import Fraction as F
from math import comb, log, log1p

from scipy.integrate import quad

from bound import bounds


def entropy(n,k):
    u = n - k
    p, rem = divmod(n-1,u)
    assert not rem
    def coeff(r):
        return [(-1)**j * comb(r,j) for j in range(r+1)]
    # D(t) in x=t/(u+t). Polynomial since p is integral.
    d = [F(0) for _ in range(n+1)]
    b = F(k*u,n*(n-1))
    d[0] = b
    for j,v in enumerate(coeff(n-1)):
        d[j] -= b*v
        d[j+1] -= b*u*v
    for i,v in enumerate(coeff(p-1)):
        for j,w in enumerate(coeff((u-1)*p)):
            d[2+i+j] -= F(k*u*u*v*w,(n-1)*(p+j+1))
    assert d[0] == 0
    at_one = sum(v*F(1,u+1)**j for j,v in enumerate(d))
    assert bounds(n,k) == (at_one,at_one)
    # Integrate D(x)/[x (1+(u-1)x)] as A+B*ln(u).
    if u == 1:
        value = sum(v/j for j,v in enumerate(d[1:],1))
        assert value == sum(F(1,j) for j in range(1,n-1))/n
        return value, F(0)
    a, b = F(0), F(1,u-1)
    A, B = a*d[1], b*d[1]
    for j,v in enumerate(d[2:],1):
        a, b = (F(1,j)-a)/(u-1), -b/(u-1)
        A += a*v
        B += b*v
    return A, B


def quadrature(n,k):
    u = n-k
    def integrand(m):
        h = u*(1-m)*m**(u-1)
        def ce(s):
            l = s**u
            return k*(k-1)*s**(k-2)*(h*log1p(l/h)+l*log1p(h/l))
        return quad(ce,0,m,epsabs=1e-13,epsrel=1e-13)[0]
    return quad(integrand,0,1,epsabs=1e-12,epsrel=1e-12)[0]


if __name__ == "__main__":
    for n,k in ((3,2),(10,9),(10,7)):
        A,B = entropy(n,k)
        print(f"Exact additive CE inf n={n} k={k} A+B*ln({n-k}), A={A}, B={B}, nats={float(A+B*log(n-k)):.15f}")
        value = quadrature(n,k)
        print("  nested quadrature", value)
        assert abs(value - A - B*log(n-k)) < 1e-11
