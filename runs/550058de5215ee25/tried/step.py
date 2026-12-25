"""usage: step.py OUT LINES FAMILIES START-PAIR [...]   Bisect the largest step on a straight walk between two siblings at 4,096, then film both sides."""
import sys

from common import *

ROUNDS, INSIDE, FILM = 4, 9, 256

if __name__ == "__main__":
    for job in sys.argv[3 + 1 :]:
        s, n = map(int, job.split("-"))
        z = np.load(f"{sys.argv[2]}/line-{job}.npz")
        S = np.load(f"{sys.argv[3]}/family-{s}.npz")["s4096"].astype(float)
        a, b = z["pair"]
        point = lambda q: ((1 - q) * S[a] + q * S[b]).astype("f")
        y = z["acc"].mean(1)
        i = int(np.abs(np.diff(y)).argmax())
        lo, hi, ylo, yhi = i / 16, (i + 1) / 16, y[i], y[i + 1]
        path = [(hi - lo, yhi - ylo)]
        for _ in range(ROUNDS):
            g = np.linspace(lo, hi, INSIDE + 2)
            v = np.r_[ylo, live([point(q) for q in g[1:-1]], s, 4096)[0].mean(1), yhi]
            i = int(np.abs(np.diff(v)).argmax())
            lo, hi, ylo, yhi = g[i], g[i + 1], v[i], v[i + 1]
            path.append((hi - lo, yhi - ylo))
        ages = range(4096 + FILM, END + 1, FILM)
        acc, kept = live([point(lo), point(hi)], s, 4096, keep=ages, checks=ages, rows=8192)
        np.savez(f"{sys.argv[1]}/step-{job}.npz", path=path, spot=(lo, hi), late=(ylo, yhi), acc=acc, W=np.stack([kept[t][:, 0] for t in ages], 1))
        print(job, np.round([p[1] for p in path], 3), flush=True)
