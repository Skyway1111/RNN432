"""Evolution of the signed split, its optimizer history and the two decision boundaries."""
import numpy as np

from az import centers as c, overlap as o, response
from law import basis, ratio, project
from train import early

CENTER = np.array([1., -1.])
NORM2 = 2*np.log(2.) - 1
RAW = np.array([9, 9, 9, 0, 0])


def mv(A, v):
    return (A @ v[..., None])[..., 0]


def transpose(A):
    return A.transpose(0, 2, 1)


def mobility(theta, v, policy):
    D = c.FREQUENCY/(np.sqrt(v)+1.e-8)
    for j in [0, 1]:
        k = policy[:, j]
        if np.all(k == 9):
            continue
        t = slice(2*j, 2*j+2)
        z = np.log(theta[:, t])
        base = np.log(D[:, t]).mean(1, keepdims=True)
        e = (z-z.mean(1, keepdims=True)) * np.where(k == 9, 0, k)[:, None]
        D[:, t] = np.where((k == 9)[:, None], D[:, t], np.exp(base + e))
    k = policy[:, 2]
    if np.any(k != 9):
        d = np.log(D[:, 4:]).reshape(-1, 2, 2)
        prod = theta[:, None, :2] * theta[:, 2:4, None]
        z = np.log(prod)
        e = (z - z.mean((1, 2), keepdims=True)) * k.clip(-1, 1)[:, None, None]
        f = d.mean((1, 2), keepdims=True) + e
        for h in [2, 3]:
            f = np.where((k == h)[:, None, None], d.mean(h-1, keepdims=True), f)
        D[:, 4:] = np.where((k == 9)[:, None], D[:, 4:], np.exp(f.reshape(-1, 4)))
    return D


def covariance(H, M, eta, feedback=True):
    """Stationary AR(2) covariance by eigenmode. Return E and diagonal innovations."""
    v, U = np.linalg.eigh(M)
    b = eta*.1*v
    a = 1.9 - H[:, None]*b
    ai, aj = a[:, :, None], a[:, None, :]
    den = (.01 * (1.9**2 - ai*aj) + .9*(ai-aj)**2) / .19
    if np.any(den <= 0):
        raise ValueError("unstable center")
    transfer = b[:, :, None]*b[:, None, :] / den
    maps = U[:, :, :, None]*U[:, :, None, :] * transfer[:, None]
    V = (U[:, None] @ maps @ transpose(U)[:, None]).transpose(0, 2, 3, 1)
    q0 = H[:, None]*NORM2/1024
    q = np.repeat(q0, 2, axis=1)
    if feedback:
        gain = V.diagonal(axis1=1, axis2=2).transpose(0, 2, 1)
        for _ in range(14):
            w = np.maximum(0., mv(gain, q))
            corr = c.multiplier(H[:, None]/c.H0*np.sqrt(w)) - H[:, None]*w
            q = q0 + H[:, None]*np.maximum(corr, 0.)/1024
    return mv(V, q[:, None]), q


def field(theta, v, eta, policy, scheme="law", check=False):
    A, B, lam, _ = c.coord(theta)
    if np.min(lam) <= 0 or np.min(theta[:, :4]) <= 0:
        raise ValueError("invalid overlap")
    S = A+B
    H = c.H0*S
    z = c.rebuild(theta, c=np.tile(CENTER, (len(S), 1)))
    J = c.jac(z)
    N = J[:, 4:]
    T, _, _ = basis(z)
    D = mobility(z, v, policy)
    R = N*D[:, None, :]
    M = R @ transpose(N)
    L = transpose(np.linalg.solve(M, R))
    E, q = covariance(H, M, eta, scheme != "linear")
    g, r, P = ratio(A, B, lam)
    if scheme == "bulk":
        r = np.zeros_like(r)
    if scheme == "exact":
        grad = c.flux(z)[0]
        g = (grad[:, 0]*A + grad[:, 1]*B)/S
        r = (grad[:, 1]-grad[:, 0])*A*B/S
        P = grad[:, 2:4]
    # Momentum-only interventions leave the raw second moment update intact.
    base = g[:, None]*J[:, :2].sum(1) + (P[:, :, None]*J[:, 2:4]).sum(1)
    rest = -r[:, None]*T.sum(1)
    dose = policy[:, 4]
    edit = -r[:, None] * (np.choose(dose, [0., -1., 1., -1.])[:, None]*T[:, 0] +
                          np.choose(dose, [0., -1., 1., 1.])[:, None]*T[:, 1])
    warp, drag = c.curvature(z, L, E, H)
    if scheme == "cold":
        warp *= 0
        drag *= 0
    raw = (base+rest+edit+warp+drag)*D-.001*z
    speed = raw - mv(L, mv(N, raw))
    if check:
        G, cov = project(z, D, raw)
        np.testing.assert_allclose(mv(G, mv(T, speed)), cov, atol=1e-12, rtol=1e-10)
    mu = (speed+.001*z)/D - edit
    newv = (N * mv_matrix(N, E, q, H)).sum(1) + mu**2
    return speed, newv, L, N


def mv_matrix(N, E, q, H):
    return (E @ N) * H[:, None, None]**2 + q[:, :, None]*N


def integrate(start, age, stops, policy, scheme="law", block=128):
    """Short, frozen drift blocks. Recenter via the lowest cost normal displacement."""
    t,m,v = c.pack(start,age)
    lr = response.rates(2, age, stops[-1]-age)
    _, _, L, N = field(t, v, lr[0], policy, scheme)
    normal = mv(L, CENTER-c.coord(t)[3])
    p = mobility(t, v, policy)*m
    t = t + normal - 9*lr[0]*(p-mv(L,mv(N,p)))
    pred = []
    count = 0
    for target in stops:
        while age+count < target:
            k = min(target-age-count, block, max(4, count//2) if count<2*block else block)
            eta = lr[count:count+k].mean()
            kind = "exact" if scheme == "bridge" and age+count < 4096 else scheme
            u, vn, _, _ = field(t, v, eta, policy, kind)
            t = t + k*eta*u
            f = .999**k * (1-.999**(age+count))/(1-.999**(age+count+k))
            if scheme != "frozen":
                v = v*f + vn*(1-f)
            count += k
        if np.min(t[:, :4]) <= 0 or np.min(c.coord(t)[2]) <= 0 or not np.isfinite(t).all():
            raise ValueError("invalid forecast")
        pred.append(c.rebuild(t, c=np.tile(CENTER, (len(t), 1))))
    decay = np.cumprod(1-.001*lr)[np.array(stops)-age-1]
    return c.expand(start[:, None, 0], np.stack(pred, 1), decay)


def forecast(states, age, stops, policy=None, scheme="law", block=128, switch=4096):
    """Predict W without sampling batches. Unformed or unstable fronts hold at last cut."""
    states = np.ascontiguousarray(states)
    if age < switch:
        assert stops[0] > switch
        states = early(states, age, switch)
        age = switch
    if policy is None:
        policy = np.tile(RAW, (len(states), 1))
    assert policy.shape == (len(states), 5) and (policy[:, 3]==0).all()
    eligible = np.array([o.eligible(w) for w in states[:, 0]])
    out = np.repeat(states[:, None, 0], len(stops), 1)
    ok = eligible.copy()

    def part(i):
        if not len(i):
            return
        try:
            with np.errstate(invalid="raise", over="raise", divide="raise"):
                if scheme == "centers":
                    h = [t-age for t in stops]
                    opts = np.tile([1.,1.,1.,1.,1024.,0.,1.], (len(i), 1))
                    f = c.forecast(states[i], age, opts, h, block=block)
                    ok[i] = f.valid
                    decay = np.cumprod(1-.001*response.rates(2, age, h[-1]))[np.array(h)-1]
                    out[i] = c.expand(states[i, None, 0], f.theta, decay)
                else:
                    out[i] = integrate(states[i], age, stops, policy[i], scheme, block)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            if len(i) == 1:
                ok[i] = False
            else:
                for sub in np.array_split(i, 2):
                    part(sub)

    use = np.flatnonzero(eligible)
    for k in range(0, len(use), 512):
        part(use[k:k+512])
    return out, eligible, ok
