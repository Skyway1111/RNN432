"""Early, data-free forecasts and predictions from the unedited step-8192 state."""
from pathlib import Path
import argparse

import numpy as np

from experiment import END, PREFIX, digest, read_blocks


def exact(w):
    # On x=±1 z(y) is a linear spline. Clear denominators and test both tails and each knot.
    fractions = [float(x).as_integer_ratio() for x in w]
    scale = max(q for p, q in fractions)
    a, b, r, u, v, t, c, d, e, f = [p*(scale//q) for p, q in fractions]
    def z(g, h):
        return (e-c)*max(0, g)+(f-d)*max(0, h)
    values = [z(a, b), z(-a, -b)]
    for angle in [-1, 1]:
        p, q = max(0, a*angle), max(0, b*angle)
        g, h = r*p+u*q, v*p+t*q
        values.append(z(g, h))
        if a:
            values.append(z(0, (h*a-b*g)*(1 if a>0 else -1)))
        if b:
            values.append(z((g*b-a*h)*(1 if b>0 else -1), 0))
    return int(min(values) < 0)-int(max(values) > 0) if any(values) else 2


def sides(w):
    return np.fromiter(map(exact, w.reshape(-1, 10)), np.int8).reshape(w.shape[:-1])


def predictions(state):
    y = state[..., 0, :]
    a = y[..., :2]
    d = y[..., 8:]-y[..., 6:8]
    k = abs(a).argmax(-1)
    def take(x, i):
        return np.take_along_axis(x, i[..., None], axis=-1)[..., 0]
    A = take(abs(a), 1-k)
    C = take(abs(a*d), k)
    D = take(abs(d), 1-k)
    sigma = np.sqrt(take(state[..., 2, :], 2+3*k)/(1.-.999**PREFIX))
    eta = .04/np.sqrt(2.)*(PREFIX/END)*.01**(2*PREFIX/2**20)
    P = eta*C*C/(8*1024*(sigma+1e-8))
    S = sides(y)
    weak = (abs(S)==1) & (A>.06) & (A<.55)
    read = (abs(S)==1) & (D>.55) & (D<2.5)
    when = np.minimum(END+1, PREFIX*(3.25/np.maximum(P, 1e-30))**.2)
    return dict(k=k, A=A, C=C, D=D, sigma=sigma, P=P, S=S, risk=weak, read=read, when=when)


def freeze(root):
    z = dict(np.load(root/"starts.npz"))
    s = read_blocks(root, "prefix", len(z["seed"]))
    state = s["family"][:, :, 0]
    y = predictions(state)
    print("seed, ordinary and detached unedited 8192 states + predictions", digest(z["seed"], state, *y.values()))
    for keep in [z["weak"][:, 0] != z["weak"][:, 1], z["weak"][:, 0] == z["weak"][:, 1]]:
        print("N", int(keep.sum()), "1-sided weak, radial, measured S, Y risk, readout U,D",
              *(np.sum(abs(v[keep])==1, axis=0) for v in [z["weak"], z["radial"], y["S"], y["risk"], y["read"]]))
    np.savez(root/"frozen.npz", **y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    freeze(parser.parse_args().root)
