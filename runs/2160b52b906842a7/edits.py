"""Decision effects of removing order and order-by-branch variation at the final readout."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from cases import O, T, ci, portion, vector, rng


def center(d):
    return d - d.mean(axis=-1, keepdims=True)


def mean(x, w):
    return np.average(x, axis=0, weights=w)


def energy(d):
    return np.sum(center(d)**2, axis=-1)


def split_order(d):
    j = (d[:, :1] - d[:, 1:]) / 2
    return T * j, j


def joint(a):
    return a.all((1, 2)).astype(float)


def branches(a):
    return a.mean(2)


def avg(a):
    return a.mean((1, 2))


class Eval:
    def __init__(self, model, c):
        self.m, self.c, self.w = model, c, c.w
        h = model.forward(c.x)
        self.z = h @ model.wo.T
        self.v = (h[:, :, 0] - h[:, :, 1]) / 2
        self.u = (self.v[:, 0] - self.v[:, 1]) / 2
        self.contrib = 4 * self.u * (model.wo[c.a] - model.wo[c.b])
        self.I = self.contrib.sum(1)
        self.acc = self.z.argmax(-1) == c.y
        self.sign = T * O[..., 0]
        self.margin = self.sign * c.pair(self.z)
        self.tie = c.y == np.minimum(c.a, c.b)[:, None, None]
        self.pair = self.pair_ok(self.z)
        np.testing.assert_allclose(self.I, self.margin.sum((1, 2)), rtol=2e-12, atol=2e-11)

    def pair_ok(self, z):
        gap = self.sign * self.c.pair(z)
        return (gap > 0) | ((gap == 0) & self.tie)

    def scores(self):
        norm2 = np.sum(center(self.m.wo.T)**2, axis=1)
        return self.m.scores(self.c.k) | dict(
            calI=mean(self.contrib, self.w),
            rmsP=np.sqrt(mean(self.u**2, self.w) * norm2),
            rmsO=np.sqrt(mean(np.mean(self.v**2, 1), self.w) * norm2))

    def order(self, ids):
        return self.v[..., ids] @ self.m.wo[:, ids].T

    def edited(self, d):
        return self.z - d[:, :, None] * O

    def did(self, d):
        return self.edited(d).argmax(-1) == self.c.y

    def pure(self, d):
        """Pure removal vs two prefix-only edits with identical per-corner norm and support."""
        effect, sham = split_order(d)
        remove = self.did(effect)
        p, q = self.did(sham), self.did(-sham)
        return (joint(self.acc) - joint(remove), avg(self.acc) - avg(remove),
                joint(self.acc) - (joint(p) + joint(q)) / 2,
                avg(self.acc) - (avg(p) + avg(q)) / 2)

    def overview(self, name):
        w, c = self.w, self.c
        p = self.z == self.z.max(-1, keepdims=True)
        strict = self.acc & (p.sum(-1) == 1)
        scale = 1 + np.abs(self.margin).sum((1, 2))
        positive = self.I > 1e-10 * scale
        C = np.abs(self.contrib).sum(1)
        alt = self.edited(split_order(self.v @ self.m.wo.T)[0])
        residual = self.sign * c.pair(alt)
        assert np.max(np.abs(residual.sum((1, 2))) / scale) < 1e-10
        assert not (residual.min((1, 2)) > 1e-10 * scale).any()
        print(name, "joint", ci(joint(self.acc), w), "strict/pair/unweighted",
              vector((mean(joint(strict), w), mean(joint(self.pair), w), joint(self.acc).mean())),
              "old acc H,L min", vector(mean(branches(self.acc), w)),
              "natural", vector(np.average(branches(self.acc), weights=c.mass, axis=0)),
              "winner ties", f"{mean(avg(p.sum(-1)>1),w):.6g}")
        print("  I", ci(self.I, w), "I+ / E|I| / E sum|Ii| / cancellation",
              vector((mean(positive, w), mean(abs(self.I), w), mean(C, w),
                      1 - mean(abs(self.I), w) / mean(C, w))),
              "additive disagreement lower estimate", ci(w * joint(self.acc) / 2),
              "full pure KO joint (roundoff)", f"{mean(joint(alt.argmax(-1)==c.y),w):.6g}")

    def single(self, name, scores, verbose=True):
        w = self.w
        shape = self.contrib.shape
        P, E = np.empty(shape, np.int8), np.empty(shape, np.int8)
        pm, em, pjsham, pmsham = (np.empty(shape, np.float32) for _ in range(4))
        for i in range(shape[1]):
            d = self.order([i])
            P[:, i], pm[:, i], pjsham[:, i], pmsham[:, i] = self.pure(d)
            order = self.did(d)
            E[:, i], em[:, i] = joint(self.acc) - joint(order), avg(self.acc) - avg(order)
        best = {key: int(s.argmax()) for key, s in scores.items()}
        i = best["prod"]
        print(name, "choices", best, "actual max P/O", mean(P, w).argmax(), mean(E, w).argmax())
        if verbose:
            print("  i", *scores, "testI Jpure Jorder Jsham Mpure Morder Msham")
            table = np.stack([*scores.values(), mean(self.contrib, w),
                              *(mean(x, w) for x in (P, E, pjsham, pm, em, pmsham))], 1)
            for j, row in enumerate(table):
                print(f" {j:2}", " ".join(f"{v:.6f}" for v in row))
        sham_gain = pm[:, i] - pmsham[:, i]
        print("  prod Jpure", ci(P[:, i], w), "Jorder", ci(E[:, i], w),
              "Jpure-sham", ci(P[:, i] - pjsham[:, i], w), "Mpure-sham", ci(sham_gain, w))
        return Singles(scores, P, E, mean(pm, w), mean(sham_gain, w))

    def group(self, label, mask, sign, single_sum=None):
        w, c = self.w, self.c
        d = self.order(mask)
        swap = c.swap(d)
        np.testing.assert_allclose(c.pair(d), -c.pair(swap), atol=0, rtol=0)
        np.testing.assert_allclose(energy(d), energy(swap), rtol=2e-12, atol=1e-20)
        length = np.sqrt(energy(d))
        dose = np.divide(length.min(1, keepdims=True), length, out=np.zeros_like(length), where=length > 0)
        equal = d * dose[..., None]
        norm = np.sqrt(energy(equal))
        np.testing.assert_allclose(norm[:, 0], norm[:, 1], atol=2e-12, rtol=1e-11)
        p, m, sp, sm = self.pure(d)
        raw = self.did(d)
        loss = branches(self.acc) - branches(raw)
        pair = branches(self.pair) - branches(self.pair_ok(self.edited(d)))
        sham = branches(self.acc) - branches(self.did(swap))
        normloss = branches(self.acc) - branches(self.did(equal))
        normsham = branches(self.acc) - branches(self.did(c.swap(equal)))
        directional = {key: sign * (v[:, 0] - v[:, 1]) for key, v in
                       (("dir", loss), ("ab", loss - sham), ("eq", normloss),
                        ("eq-ab", normloss - normsham), ("pair", pair))}
        gain = self.contrib[:, mask].sum(1)
        print(" ", label, "I", ci(gain, w), "share", portion(gain, self.I, w),
              "rms H,L", vector(np.sqrt(mean(length**2, w))),
              "equal active/mean retained H,L", vector((mean(norm[:, 0] > 0, w), *mean(dose, w))))
        print("    H,L losses full", vector(mean(loss, w)), "pair", vector(mean(pair, w)),
              "natural", vector(np.average(loss, weights=c.mass, axis=0)),
              "ab", vector(mean(sham, w)), "eq", vector(mean(normloss, w)),
              "eq-ab", vector(mean(normloss - normsham, w)))
        print("   ", " ".join(f"{k}={ci(v,w)}" for k, v in directional.items()))
        print("    orderJ", ci(joint(self.acc)-joint(raw), w),
              "pureJ", ci(p, w), "pureJ-sham", ci(p-sp, w), "pureM", ci(m, w),
              "pureM-sham", ci(m-sm, w), "sum single pureM",
              f"{single_sum:.5f}" if single_sum is not None else "-")
        return dict(share=mean(gain, w) / mean(self.I, w),
                    **{k: mean(v, w) for k, v in directional.items()},
                    pure=mean(m-sm,w), rawH=mean(loss[:, 0],w), rawL=mean(loss[:, 1],w))

    def groups(self, name, cal, scores, singles=None, verbose=True):
        pos = self.m.wi > 0
        assert np.all(self.m.wi) and pos.any() and not pos.all()
        powers = {key: np.array([np.sum(scores[key][g]**2) for g in (pos, ~pos)])
                  for key in ("prod", "out")}
        powers["count"] = np.array([pos.sum(), (~pos).sum()])
        strength = np.stack([mean(energy(cal.order(g)), cal.w) for g in (pos, ~pos)])
        powers["rmsO"] = strength.mean(1)
        pick = {k: (1 if a > b else -1 if a < b else 0) for k,(a,b) in powers.items()}
        winner = pick["prod"] or 1
        mask = pos if winner > 0 else ~pos
        h, l = strength[int(winner < 0)]
        raw = 1 if h > l else -1 if h < l else 0
        print(name, "sign by", pick, "cal larger branch (+H/-L)", raw,
              "predictor powers (+,-)", " ".join(f"{k}={vector(v)}" for k,v in powers.items()))
        out = {}
        for g, sign in ((mask, winner), (~mask, -winner)):
            total = singles.pm[g].sum() if singles is not None else None
            out[sign] = self.group(f"sign={sign:+d}", g, sign, total)
        neg = scores["calI"] < 0
        if verbose:
            d = self.order(neg)
            p, m, _, sm = self.pure(d)
            print("  calI<0", np.where(neg)[0].tolist(), "testI", ci(self.contrib[:, neg].sum(1), self.w),
                  "pureJ", ci(p, self.w), "pureM", ci(m, self.w), "pureM-sham", ci(m-sm, self.w))
        return Group(pick, winner, raw, out)


@dataclass
class Singles:
    scores: dict
    P: np.ndarray
    E: np.ndarray
    pm: np.ndarray
    gain: float


@dataclass
class Group:
    pick: dict
    winner: int
    raw: int
    by_sign: dict


def standardize(x):
    v = center(rankdata(x, axis=-1))
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, norm, out=np.zeros_like(v), where=norm>0)


def rankings(all_single, c, seed, boots=512):
    w, n = c.w, len(c.w)
    names = [*all_single[0].scores, "mean"]
    m, d = len(all_single), len(all_single[0].pm)
    scores = np.array([list(s.scores.values()) for s in all_single])
    choice = np.zeros((m, len(names), d))
    for j, a in enumerate(scores.argmax(2)):
        choice[j, np.arange(len(a)), a] = 1
    choice[:, -1, :] = 1 / d
    pred = standardize(scores)
    print("Top net joint loss and Spearman, equally weighted model endpoints,",
          f"{boots} paired prefix bootstraps seed={seed}, conditional on fixed calibrations")
    # One set of resamples for every endpoint and control.
    y = np.stack([np.stack([s.P, s.E], 1) for s in all_single], 2)
    obs = mean(y, w)
    y = y.reshape(n, -1).astype(float)
    samples = np.empty((boots, y.shape[1]))
    rnd = rng(seed)
    for start in range(0, boots, 32):
        cnt = rnd.multinomial(n, np.full(n, 1/n), size=min(32, boots-start)) * w
        samples[start:start+len(cnt)] = (cnt @ y) / cnt.sum(1, keepdims=True)
    draws = np.concatenate([obs[None], samples.reshape(boots, 2, m, d)])
    top = np.einsum("bmjd,jld->bml", draws, choice) / m
    rho = np.einsum("bmjd,jld->bml", standardize(draws), pred) / m
    rho = np.concatenate([rho, np.zeros((*rho.shape[:-1], 1))], axis=-1)
    def summarize(v):
        lo, hi = np.percentile(v[1:], [2.5, 97.5])
        return f"{v[0]:.5f}[{lo:.5f},{hi:.5f}]"
    for kind, label in enumerate(("pure", "order")):
        print(label, "selector loss rho prod-minus-loss prod-minus-rho")
        for i, key in enumerate(names):
            print(f"  {key:5}", *(summarize(v[:, kind, i]) for v in (top, rho)),
                  *(summarize(v[:, kind, 0] - v[:, kind, i]) for v in (top, rho)))
        print("  oracle-on-test (optimistic)", f"{obs[kind].max(1).mean():.6f}")


def counts(single, group):
    if single:
        print("single pureM > sham", sum(s.gain > 0 for s in single), "/", len(single))
    g = [s.by_sign[s.winner] for s in group]
    print("chosen-group counts /", len(g),
          {k:int(sum(row[k] > threshold for row in g)) for k,threshold in
           (("share",.5), ("dir",0), ("ab",0), ("eq",0), ("eq-ab",0), ("pair",0), ("pure",0))})
    print("chosen-group damage sign from raw branch RMS", sum(int(s.raw * s.winner * r["dir"] > 0)
                                                               for s,r in zip(group,g)), "/", len(g))
    for key in group[0].pick:
        z = [s.by_sign[s.pick[key]] for s in group if s.pick[key]]
        print("  sign selector", key, "non-ties", len(z), "share>.5, dir>0, ab>0, eq>0, pure>0",
              [int(sum(a[k] > t for a in z)) for k,t in (("share",.5),("dir",0),("ab",0),("eq",0),("pure",0))])
