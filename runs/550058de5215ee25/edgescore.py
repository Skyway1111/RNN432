"""usage: edgescore.py DIR   Two copies that start almost identical and end apart: when do they part, in which unit, and what does the better copy have?"""
import sys
from pathlib import Path

import numpy as np

from filmscore import look

np.set_printoptions(precision=2, suppress=True, linewidth=200)


def parts(w):
    """Share of a weight difference that touches each unit."""
    q = w**2
    R, O = q[..., 16:272].reshape(*q.shape[:-1], 16, 16), q[..., 272:].reshape(*q.shape[:-1], 10, 16)
    u = q[..., :16] + R.sum(-1) + R.sum(-2) + O.sum(-2)
    return u / u.sum(-1, keepdims=True)


def read(p):
    z = np.load(p)
    W, acc = z["W"].astype(float), z["acc"].astype(float)
    F = acc[:, 47:].mean(1)
    if F[0] > F[1]:
        W, acc, F = W[::-1], acc[::-1], F[::-1]  # the second copy is the better one
    on = np.stack([look(w)[2][:, -1] for w in W])
    d = W[1] - W[0]
    dist = np.linalg.norm(d, axis=1) / np.linalg.norm(W, axis=2).mean(0)
    apart = np.abs(on[1] - on[0])
    t = int(np.argmax(apart.max(1) > 0.1)) if (apart.max(1) > 0.1).any() else -1
    k = int(apart[t].argmax())
    sw = ((on > 0.05) & (on < 0.95)).sum(2)
    # Smoothed count of switches, so a unit hovering at a cutoff does not flip it.
    soft = (4 * on * (1 - on)).sum(2)
    return dict(name=p.stem, gap=F[1] - F[0], path=np.abs(z["path"][:, 1]), width=z["path"][-1, 0], dist=dist, t=256 * (t + 1), k=k, unit=(on[0, t, k], on[1, t, k]),
                share=np.sort(parts(d[t]))[::-1][:3], sw=sw, soft=soft, acc=acc, on=on, t01=256 * (1 + int(np.argmax(dist > 0.01))), t10=256 * (1 + int(np.argmax(dist > 0.1))))


if __name__ == "__main__":
    E = [read(p) for p in sorted(Path(sys.argv[1]).glob("edge-*.npz"))]
    print("edge          gap at each round of bisection        width    apart by 1% / 10%   first unit to differ: update, unit, on-share worse/better   top units' share of the difference   switches worse/better at +0, +1,024, +2,048, +4,096")
    for e in E:
        i = e["t"] // 256 - 1
        j = [min(i + s, 63) for s in (0, 4, 8, 16)]
        print(f"{e['name'][5:]:10s} {np.round(e['path'], 3)}  {e['width']:.1e}  {e['t01']:6d} {e['t10']:6d}   {e['t']:6d} {e['k']:3d}  {e['unit'][0]:.2f}/{e['unit'][1]:.2f}   {e['share']}   " + " ".join(f"{e['sw'][0, q]}/{e['sw'][1, q]}" for q in j))
    g = np.array([e["gap"] for e in E])
    print(len(E), "edges. gap left after four rounds over the gap at the start:", np.median([e["path"][-1] / e["path"][0] for e in E]).round(2), " still over .02:", np.mean(g > 0.02).round(2))
    ok = [e for e in E if e["gap"] > 0.02]
    for s in (0, 2, 4, 8, 16):
        v = np.array([e["soft"][1, min(e["t"] // 256 - 1 + s, 63)] - e["soft"][0, min(e["t"] // 256 - 1 + s, 63)] for e in ok])
        print(f"better copy has more switching {256 * s} updates after the first unit differs: {np.mean(v > 0):.2f} of {len(ok)}   mean difference {v.mean():+.2f} units   r with gap {np.corrcoef(v, [e['gap'] for e in ok])[0, 1]:+.2f}")
