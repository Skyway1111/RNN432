"""How much can linear label-mass rules or one noise direction transfer?"""
import itertools
import sys
from time import process_time

import numpy as np

from design import HERE, N, R, TEST, TMP, field, h, histories, make_grid, panel, solve
from moments import axes, label_projection, stack
from score import load, show

INDEX = list(range(64, 96))
SIZE = 512
M = 8
NAMES = ("clean", "I", "R", "IR", "O", "IO", "RO", "IRO", "half", "other", "R-small", "O-small")


def components(u, f):
    n = f.shape[-1]
    y = (f - f.mean(-1, keepdims=True))/(n-1)
    return axes(u, y, M)[0]


def pack(c, d):
    return np.concatenate((c.reshape(2, R*M, 10), d), 1)/np.sqrt(R*M)


def label_span(c, d, power):
    """Bilinear energy after projection on arbitrary constant band rates per role."""
    basis = [label_projection(np.broadcast_to(row, (R, 3)), M, power) for row in np.eye(3)]
    b = np.stack([x[0][0].ravel() for x in basis])
    g = np.stack([x[1].ravel() for x in basis])
    z = (c.reshape(2, R, -1) @ b.T)/M
    common = z.mean(1)
    dev = z - common[:, None]
    avg = common + d.reshape(2, -1) @ g.T/(R*M)
    a0 = b @ b.T/M
    a1 = a0 + g @ g.T/(R*M)
    val = np.sum((dev[0] @ np.linalg.pinv(a0))*dev[1])/R
    return val + avg[0] @ np.linalg.pinv(a1) @ avg[1]


def models(i):
    w = panel.terminals()[i]
    a = .004*np.random.default_rng(5525100+i).normal(size=432)
    b = .004*np.random.default_rng(5525200+i).normal(size=432)
    parts = np.repeat(np.eye(3), [16, 256, 160], axis=1)*a
    norm = np.linalg.norm(parts, axis=1)
    split = ((np.arange(8)[:, None] >> np.arange(3)) & 1) @ parts
    probes = np.vstack([split, .5*a, b, parts[1:]*(norm[0]/norm[1:])[:, None]])
    assert np.allclose(probes[7], a) and np.allclose(np.linalg.norm(probes[-2:], axis=1), norm[0])
    return w+probes, norm**2


def movement(g):
    """Average the vector changes over all six orders, projected onto the net change."""
    direction = g[7]-g[0]
    shift = np.zeros(3)
    for order in itertools.permutations(range(3)):
        k = 0
        for j in order:
            nxt = k | (1 << j)
            shift[j] += (direction[nxt]-direction[k])/6
            k = nxt
    np.testing.assert_allclose(shift.sum(), direction[7]-direction[0], atol=2e-14)
    return shift


def analyze(i, n=SIZE):
    u = histories(i, n, 5525300)
    grid = make_grid(u, np.repeat(h.ROLES, n*2, axis=0), h.POWER)
    family, mass = models(i)
    responses, span, errors, variances = [], [], [], []
    for w in family:
        e, _ = solve(field.unpack(w, 16, 10), grid)
        f = e.sum(1).reshape(R, 2, n)
        errors.append(f.mean())
        variances.append(f.var(-1, ddof=1).mean())
        c, d = components(u, f)
        responses.append(pack(c, d))
        span.append(label_span(c, d, h.POWER))
    a, b = np.stack(responses, 1)
    x = a[:, :, :3].reshape(len(a), -1) @ b[:, :, :3].reshape(len(a), -1).T
    gram = .5*(x+x.T)
    return dict(gram=gram, axis=(a*b).sum(1), span=np.array(span), mass=mass/mass.sum(),
                shift=movement(gram), errors=np.array(errors), variances=np.array(variances))


def report(z):
    g = z["gram"]
    diag = g.diagonal(axis1=1, axis2=2)
    t = diag[:, 7]
    retained = 2*g[:, :, 7]-diag
    d = diag+diag[:, :1]-2*g[:, :, 0]
    total = z["axis"].sum(2)
    print("\nNoise transfer, public terminals 2160064..95. Upper 3 population cross-products.")
    print("mask, p(error), role I, M, upper/M, oracle band/M, retention on .004a upper,",
          "squared movement from clean relative to .004a")
    for j, name in enumerate(NAMES):
        print(f"{name:10}", *(round(v, 6) for v in
              (z["errors"][:, j].mean(), z["variances"][:, j].mean(), total[:, j].mean(),
               diag[:, j].sum()/total[:, j].sum(), z["span"][:, j].sum()/total[:, j].sum(),
               retained[:, j].sum()/t.sum(), d[:, j].sum()/d[:, 7].sum())))
    print("net projected change shares I R O", *(z["shift"].mean(0)/d[:, 7].mean()).round(6))
    print("relative noise energy shares", *z["mass"].mean(0).round(6))
    print("equal L2 shift by I R O relative to native input-only effect",
          *(d[:, [1, 10, 11]].mean(0)/d[:, 1].mean()).round(6))
    show({"half / target": (retained[:, 8], t),
          "other direction / target": (retained[:, 9], t),
          "clean / target": (retained[:, 0], t),
          "(half-clean) / target": (retained[:, 8]-retained[:, 0], t),
          "(half-other) / target": (retained[:, 8]-retained[:, 9], t),
          "movement I": (z["shift"][:, 0], d[:, 7]),
          "movement R": (z["shift"][:, 1], d[:, 7]),
          "movement O": (z["shift"][:, 2], d[:, 7]),
          "equal norm R/I": (d[:, 10], d[:, 1]),
          "equal norm O/I": (d[:, 11], d[:, 1]),
          "best linear label masses / M": (z["span"][:, 7], total[:, 7]),
          "upper / M": (t, total[:, 7]),
          "gap / M": (z["axis"][:, 7, 1], total[:, 7])}, 5528200)
    print("per learner retention clean, half, other, R only. Movement I R O")
    for i, row in zip(INDEX, np.c_[retained[:, [0, 8, 9, 2]]/t[:, None], z["shift"]/d[:, 7, None]]):
        print(i, *row.round(5))


def tilt():
    """Use the flat histories to predict the effect of tilting without rescoring."""
    edge = h.POWER**(-h.POWER/(h.POWER-1))
    bins = [0., .05, .10, .20, edge, 1.]
    delta, span, effect = [], [], []
    for i in TEST:
        u = histories(i)
        scores = []
        for power in [1., h.POWER]:
            with np.load(TMP/f"rows-{i}-{power}.npz") as z:
                f = z["f"]
            c, d = components(u, f)
            a, b = pack(c, d)
            e = f.var(axis=-1, ddof=1).mean()
            scores.append([label_span(c, d, power), (a*b).sum(), e])
            if power == 1.:
                x = u[..., 1]
                w = h.POWER*x**(1-1/h.POWER)
                delta.append(np.histogram(x, bins, weights=f*f*(w-1))[0]/f.size)
        span.append(scores)
        effect.append(scores[1][-1]-scores[0][-1])
    return dict(delta=np.array(delta), summary=np.array(span), change=np.array(effect), bins=bins)


def tilt_report(z):
    print("\nImportance sampling reweighting, i=32..47. x=2d-d², J=1.25*x^.2")
    print("bin boundaries", *z["bins"])
    print("contributions to Var tilt minus flat from flat rows x1000", *(z["delta"].mean(0)*1e3).round(6))
    print("predicted vs observed paired x1000", z["delta"].sum(1).mean()*1000, z["change"].mean()*1000)
    print("predicted and observed variance increase at learners",
          np.array(TEST)[z["delta"].sum(1)>0], np.array(TEST)[z["change"]>0])
    show({"linear label oracle flat / M": tuple(z["summary"][:, 0, :2].T),
          "linear label oracle tilt / M": tuple(z["summary"][:, 1, :2].T)}, 5528201)


if __name__ == '__main__':
    if sys.argv[1] == "pilot":
        z = analyze(1, 64)
        assert np.allclose(z['axis'][:, :3].sum(1), np.diag(z["gram"]))
        for p in (1., h.POWER):
            rates = np.random.default_rng(5525400).random((R, 3))
            c, d = label_projection(rates, M, p)
            ls = label_span(np.stack([c, c]), np.stack([d, d]), p)
            total = (c**2).sum()/(R*M) + (d**2).sum()/(R*M)
            np.testing.assert_allclose(ls, total, atol=1e-14)
        print("known span energy, equal-L2, Gram and additive shares passed")
    elif sys.argv[1] == "run":
        for i in (map(int, sys.argv[2:]) if sys.argv[2:] else INDEX):
            np.savez(TMP/f"mask-{i}.npz", **analyze(i))
            print("transfer", i, round(process_time(), 3), flush=True)
    elif sys.argv[1] == "pack":
        np.savez(TMP/"transfer.npz", **stack([load(TMP/f"mask-{i}.npz") for i in INDEX]))
        np.savez(TMP/"tilt.npz", **tilt())
    elif sys.argv[1] == "score":
        report(load(HERE/"transfer.npz"))
        tilt_report(load(HERE/"tilt.npz"))
