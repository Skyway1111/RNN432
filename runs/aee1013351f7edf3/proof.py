"""Independent one-token conditional checks and tests of stronger claims."""
import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre, xlogy

from exchange import R, masses, rank_mean


def gauss(k):
    x, w = roots_legendre(k)
    return (x+1)/2, w/2


def marginal(u, n):
    """Given one token, integrate its own three eligible ranks independently."""
    q = n-2
    low = u**(n-1)
    mid = (n-1)*u**q*(1-u)
    high = (n-1)*q/2*u**(q-1)*(1-u)**2
    # If first, its nearest lower neighbor is max of n−1 lower draws.
    # If third, its nearest higher neighbor is min of two higher draws.
    first = lambda v: (n-1)*v**q*q*(1-u)/(u*v+q*(1-u))
    third = lambda v: 2*(1-v)*u/(u+q*(1-u)*(1-v))
    # If second, M and T are independent upper draw and max of q lower draws.
    leak = lambda v: q*(1-u)*v/(u+q*(1-u)*v)+q*v**(q-1)*u*v/(u*v+q*(1-u))
    f, t, l = [quad(fn, 0, 1, epsabs=2e-14, epsrel=2e-14)[0] for fn in (first, third, leak)]
    return low*f+mid*(1-l)+high*t, mid


def joint_lower(a, b, q):
    """Difference from Y at the lower of two fixed quantiles a<b."""
    leave = quad(lambda c: c**q/(c+q*(1-a)), 0, a)[0]
    return a**q*np.log((a+q*(1-a))/(a+q*(1-b)))-q*leave


def conditional_joint(a, b, q):
    """Directly enumerate the two possible ranks of the lower fixed value."""
    second = lambda w: q*w**(q-1)*masses(np.array([b, a, a*w]), q)[1]
    third = lambda w: a/(a+q*(1-min(b, a+(1-a)*w)))
    return (a**q*quad(second, 0, 1)[0]+q*(1-a)*a**(q-1)*
            quad(third, 0, 1, points=[(b-a)/(1-a)])[0]-a**q)


def integrated(k):
    x, w = gauss(k)
    # Top-three density n(n−1)q t^(q−1) on 0<t<s<m<1.
    t = x[:, None, None]
    s = t+(1-t)*x[None, :, None]
    m = s+(1-s)*x[None, None, :]
    weight = 720*t**7*(1-t)*(1-s)*w[:, None, None]*w[None, :, None]*w
    a = 8*(1-m)/(s+8*(1-m))
    b = t/(t+8*(1-s))
    c = (1-a)-b
    out = np.array([(weight*v).sum() for v in
                    (1, a, c, b, a*a+b*b+c*c-.1, a*a+b*b+(1-c)**2,
                     -xlogy(a, a)-xlogy(b, b)-xlogy(c, c))])
    return out


def hard_density(u):
    # u = normalized selected quantile within the top three.
    cut = 1-u
    lower = quad(lambda a: 6*(u-a), 0, min(u, cut))[0]
    upper = quad(lambda b: 6*(b-u), max(cut, u), 1)[0]
    return lower+upper


def hard_check():
    x = np.linspace(0, 1, 129)
    diff = max(abs(hard_density(v)-6*v*(1-v)) for v in x)
    assert diff < 2e-15
    print('Z via integrating max and min selection independently, conditional transformed density max error', diff)
    # Condition on V by averaging selected lower/upper ranks over the fourth's beta density.
    for n in (4, 5, 10, 16):
        v, w = gauss(40)
        errs = []
        for u in x[1:-1]:
            h = u*v
            density = n*(n-1)*(n-2)*(n-3)/6*h**(n-4)*(1-h)**3
            selected = u*w @ (density/(1-h)*[hard_density(i) for i in (u-h)/(1-h)])
            errs.append(abs(selected-n*(n-1)*(1-u)*u**(n-2)))
        assert max(errs)<1e-12
        print('Z n, unconditional selected density max error', n, max(errs))


def check():
    for n in (3, 4, 5, 10, 16):
        q = n-2
        v = rank_mean(n)
        direct = quad(lambda w:(q+1)*w**q*q*(1-w)/(w+q*(1-w)), 0, 1, epsabs=1e-14, epsrel=1e-13)[0]
        u = np.r_[.0001, np.linspace(.01, .99, 55), .9999]
        err = max(abs(a-b) for a,b in [marginal(x, n) for x in u])
        assert abs(direct-v)<1e-14 and err<1e-13
        print(f'E n={n} r={v:.15f} direct_err={abs(direct-v):.3g} conditional_max_err={err:.3g}')
    print('E quadrature nodes, total, A,C,B, centered energy, edit², entropy nats')
    for k in (32, 64, 96):
        stats = integrated(k)
        print(k, *(f'{v:.12f}' for v in stats))
    np.testing.assert_allclose(stats[:4], [1, R, 1-2*R, R], atol=1e-12, rtol=0)
    for a, b in ((.8, .81), (.8, .97), (.5, .9)):
        diff = joint_lower(a,b,8)
        error = abs(diff-conditional_joint(a,b,8))
        assert abs(diff)>1e-4 and error<1e-12
        print('E joint conditional counterexample at a,b, true, change, check error', a,b,a**8,diff,error)
    for h in (1e-2, 1e-4, 1e-6, 1e-8):
        v = masses(np.array([[.8+h, .8, .8-h], [1-h, 1-2*h, 1-3*h]]))
        print('gap, 1.001x center mass near tie, TV and L2 near one', h,
              1-1.001*(1-v[0,1]), 1-v[1,1], np.linalg.norm(v[1]-[0,1,0]))
    assert 1-1.001*(1-v[0,1])<0
    hard_check()


if __name__ == '__main__':
    check()
