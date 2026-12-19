"""Post-outcome algebra check and attribution on the already frozen sym8192 paths."""
import numpy as np

from az import centers as c, response
from law import basis, project, ratio
from predict import covariance, field, forecast, mobility, mv, transpose, CENTER
from records import load, stats
from scores import fmt

LABELS = ["steepen", "restore", "widen", "warp", "drag", "decay"]


def split_forces(t, D, raw):
    A, B, l, h = c.coord(t)
    S = A + B
    f = A / S
    e = D[:, :4] / t[:, :4]**2
    alpha, rho = (e[:, j+1] / e[:, j:j+2].sum(1) for j in (0, 2))
    var = D[:, 4:].reshape(-1, 2, 2) * t[:, 2:4, None]**2
    psi = var[:, 0] / var.sum(1)
    I = np.array([1., 0.])
    g, r, P = ratio(A, B, l)
    F = f[:, None]
    dx = l * (I-alpha[:, None]) + S[:, None]*h * (F*(1-I) + psi*(I-F))
    dy = l * (1-rho[:, None]-psi)
    ds = S[:, None] * np.c_[f-alpha, f-rho]
    terms = [g[:, None]*ds, -np.c_[r, r], np.c_[(P*dx).sum(1), (P*dy).sum(1)]]
    G, b = project(t, D, raw)
    np.testing.assert_allclose(sum(terms), b, atol=2.e-14, rtol=1.e-10)
    return G, terms


def terms(t, v, eta, policy):
    u, vn, L, _ = field(t, v, eta, policy, check=True)
    z = c.rebuild(t, c=np.broadcast_to(CENTER, (len(t), 2)))
    D = mobility(z, v, policy)
    T, _, _ = basis(z)
    J = c.jac(z)
    A, B, lam, _ = c.coord(z)
    g, r, P = ratio(A, B, lam)
    raw = g[:, None]*J[:, :2].sum(1) - r[:, None]*T.sum(1) + (J[:, 2:4]*P[..., None]).sum(1)
    G, b = split_forces(z, D, D*raw)
    H = c.H0*(A+B)
    N = J[:, 4:]
    E = covariance(H, (N*D[:, None]) @ transpose(N), eta)[0]
    warp, drag = c.curvature(z, L, E, H)
    b += [project(z, D, a)[1] for a in [D*warp, D*drag, -.001*z]]
    x = np.linalg.solve(G, np.stack(b, -1))
    np.testing.assert_allclose(x.sum(-1), mv(T, u), atol=2.e-13, rtol=1.e-8)
    return u, vn, x.sum(1)


def report():
    q = load("sym8192p")
    tags = ["D", "U0", "R0", "both", "U-", "R+", "law"]
    cols = [list(q["names"]).index(tag+s) for tag in tags for s in ["-", "+"]]
    n, k = len(q["seed"]), len(cols)
    state = q["init"][:, cols].reshape(-1, 3, 10)
    policy = np.tile(q["cfg"][cols], (n, 1))
    age = 8192
    t, m, v = c.pack(state, age)
    assert not np.any(m)
    np.testing.assert_allclose(c.coord(t)[3], np.broadcast_to(CENTER, (n*k, 2)), atol=1.e-14)
    def gain(z):
        a = z.reshape(n, -1, 2, *z.shape[1:])
        return (a[:, :, 1] - a[:, :, 0]).mean(0)/.4
    lr = response.rates(2, age, 32768)
    count = 0
    total = np.zeros((n*k, len(LABELS)))
    print("Exploratory decomposition of locked sym8192 predictions. Per term integral of d log(A/B), paired gain scale.")
    for j, stop in enumerate(q["horizons"]):
        while count < stop:
            size = min(stop-count, 128, max(4, count//2))
            eta = lr[count:count+size].mean()
            u, vn, pieces = terms(t, v, eta, policy)
            total += size*eta*pieces
            t += size*eta*u
            f = .999**size * (1-.999**(age+count))/(1-.999**(age+count+size))
            v = v*f + vn*(1-f)
            count += size
        A, B, _, _ = c.coord(t)
        locked = stats(q["forecast"][:, cols, j])[0].ravel()
        np.testing.assert_allclose(np.log(A/B), locked, atol=1.e-11, rtol=2.e-11)
        if stop in (2048, 16384, 32768):
            print("horizon", stop, "gain", *LABELS, "Euler residual")
            for name, a, b in zip(tags, gain(locked), gain(total)):
                print(name, fmt(np.r_[a, b, a-1-b.sum()]))


    cold, _, valid = forecast(state, age, age+q["horizons"], policy, scheme="cold")
    print("Same arms, projected forecast with warp and drag omitted, failed", sum(~valid))
    g = gain(stats(cold)[0])
    for tag, values in zip(tags, g):
        print(tag, fmt(values))


if __name__ == "__main__":
    report()
