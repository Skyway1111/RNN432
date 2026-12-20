"""Development only. Choose the time allocation before any test outcomes."""
import numpy as np

from paths import CUTS, IDX, TMP, BASE


def load(tag):
    return np.load(TMP/f"dev{tag}.npy")


def describe(w, x):
    z, r = [], []
    for f in w:
        h = np.zeros((len(x), 16))
        a, b, o = f[:16], f[16:272].reshape(16, 16), f[272:].reshape(10, 16)
        inc = np.diff(np.maximum.accumulate(x.clip(0), axis=1), axis=1, prepend=0)
        err = np.zeros(16)
        for t in range(10):
            h = np.maximum(0, h @ b.T + x[:, t:t+1] * a)
            err += ((h / np.where(a > 0, a, 1) - inc[:, t:t+1])**2).mean(0)
        z.append((h @ o.T).argmax(-1))
        r.append(np.where(a > 0, err, np.inf).argmin() if (a>0).any() else -1)
    return np.stack(z), np.array(r)


def check():
    w0 = load(0)
    truth = load(1)[:, IDX, 0]
    x = np.random.default_rng(BASE+7000).standard_normal((1024, 10))
    y = x.argsort(axis=1)[:, -2]
    for j, age in enumerate(CUTS):
        choice, r = describe(truth[:, j], x)
        print(age, "accuracy", np.mean(choice == y))
        print("tag rawW/frozen shrunkW/frozen recentSign shrunkRecent/zero same wrong accuracy detector")
        for tag in "FUCQ":
            p = load(tag)[:, IDX, 0]
            d = p[:, j]-w0
            g = truth[:, j]-w0
            dx = p[:, j] - (p[:, j-1] if j else w0)
            gx = truth[:, j] - (truth[:, j-1] if j else w0)

            def shrink(a, b):
                out = a.copy()
                for k in (slice(16), slice(16, 272), slice(272, 432)):
                    c = (a[:, k]*b[:, k]).sum(-1)
                    v = (a[:, k]**2).sum(-1)
                    out[:, k] *= ((c.sum()-c)/(v.sum()-v))[:, None]
                return out

            ch, role = describe(p[:, j], x)
            same = ch == choice
            print(tag, np.round([np.sum((d-g)**2)/np.sum(g**2),
                                 np.sum((shrink(d, g)-g)**2)/np.sum(g**2),
                                 np.mean(np.sign(dx)*np.sign(gx)+1)/2,
                                 np.sum((shrink(dx, gx)-gx)**2)/np.sum(gx**2),
                                 np.mean(same), np.mean(same[choice != y]), np.mean(ch == y), np.mean(r == role)], 5))


if __name__ == "__main__":
    check()
