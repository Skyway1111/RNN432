"""usage: edge.py OUT SCALES_DIR BASE:SCALE [...]   Bisect one jump in later accuracy down to nearly identical starts, then film both copies."""
import sys

from common import *
from scales import SCALES

ROUNDS, INSIDE, FILM = 4, 9, 256


def point(b, a):
    """Start of base b after turning by angle a toward its fixed random direction."""
    w, v = birth(b), birth(b + 500000)
    v = v - (v @ w) / (w @ w) * w
    v *= np.linalg.norm(w) / np.linalg.norm(v)
    return np.cos(a) * w + np.sin(a) * v


if __name__ == "__main__":
    for job in sys.argv[3:]:
        b, k = map(int, job.split(":"))
        y = np.load(f"{sys.argv[2]}/scales-{b}.npz")["acc"].mean(1)
        lo, hi, ylo, yhi = 0.0, SCALES[k], y[0], y[k + 1]
        path = [(hi - lo, yhi - ylo)]
        for _ in range(ROUNDS):
            a = np.linspace(lo, hi, INSIDE + 2)
            s = np.r_[ylo, live([fresh(point(b, q)) for q in a[1:-1]], b)[0].mean(1), yhi]
            i = int(np.abs(np.diff(s)).argmax())
            lo, hi, ylo, yhi = a[i], a[i + 1], s[i], s[i + 1]
            path.append((hi - lo, yhi - ylo))
        ages = range(FILM, END + 1, FILM)
        acc, kept = live([fresh(point(b, lo)), fresh(point(b, hi))], b, keep=ages, checks=range(FILM, END + 1, FILM), rows=8192)
        np.savez(f"{sys.argv[1]}/edge-{b}-{k}.npz", path=path, angle=(lo, hi), late=(ylo, yhi), acc=acc, W=np.stack([kept[t][:, 0] for t in ages], 1))
        print(job, np.round([p[1] for p in path], 3), flush=True)
