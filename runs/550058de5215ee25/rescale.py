"""usage: rescale.py OUT AGE BASE [BASE ...]   Grow a start to AGE, change every unit's scale without changing the function, train on. Same data for all arms."""
import sys

from common import *


def rescale(s, c):
    """Multiply unit i's output by c[i]. Weights and first moments follow the gradient's own rule, second moments its square."""
    f = np.concatenate([c, (c[:, None] / c[None]).ravel(), np.tile(1 / c, 10)])
    return np.stack([s[0] * f, s[1] / f, s[2] / f**2]).astype("f")


def balance(w):
    """Scales that equalize the incoming and outgoing length of every unit."""
    c = np.ones(16)
    for _ in range(200):
        v = rescale(np.stack([w, w, w]).astype(float), c)[0].astype(float)
        a, R, O = v[:16], v[16:272].reshape(16, 16), v[272:].reshape(10, 16)
        R = R - np.diag(np.diag(R))
        c *= ((R**2).sum(0) + (O**2).sum(0)) ** 0.25 / (a**2 + (R**2).sum(1)) ** 0.25
    return c


if __name__ == "__main__":
    age = int(sys.argv[2])
    for b in map(int, sys.argv[3:]):
        _, kept = live([fresh(birth(b))], b, 0, age, keep=(age,), checks=())
        s, g = kept[age][0], np.random.default_rng([5824000, b])
        z = [g.standard_normal(16) for _ in range(2)]
        arms = [s, *(rescale(s, np.exp(q * v)) for q in (0.1, 0.3, 0.7) for v in z), rescale(s, balance(s[0]))]
        acc, _ = live(arms, b, age)
        own, _ = live([s], b + 1000000, age)
        np.savez(f"{sys.argv[1]}/rescale-{age}-{b}.npz", acc=np.concatenate([acc, own]), W=np.stack([a[0] for a in arms]))
        print(b, np.concatenate([acc, own]).mean(1).round(3), flush=True)
