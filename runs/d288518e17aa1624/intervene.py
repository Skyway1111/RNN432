"""Predict changed decisions on new threshold interventions without access to native logits."""

import numpy as np
from scipy.special import ndtr

from decoder import GROUPS, Batch, pulse, rng
from report import simultaneous, table

SEED = 5513500
ARMS = ("target", "random", "target equal", "random equal")
RULES = ("frozen", "edited", "mass2", "jump2", "mass4", "split", "native")
FIELDS = ("changed", "predicted", "both", "lost", "fixed", "lossHit", "fixHit", "nativeWrong", "sameWrong",
          "middle", "middleBoth", "meanDose", "meanActiveNorm")


def metrics(pred, new, native, after, label, rank, dose, strength):
    switch = after != native
    guess = pred != new
    both = switch & (pred == native) & (new == after)
    loss = (native == label) & (after != label)
    fix = (native != label) & (after == label)
    oldwrong = native != label
    middle = rank == 1
    return np.array([np.mean(z) for z in (switch, guess, both, loss, fix, both & loss, both & fix,
                                         oldwrong, oldwrong & (pred == native), switch & middle,
                                         both & middle, dose, dose * strength)])


def evaluate(w, seed, k, n):
    a, _, o = w
    det = pulse(w)
    x = rng(seed, 10 + k).normal(size=(n, 10))
    b = Batch(w, x, det)
    ids = np.arange(n)
    knots = ndtr(-b.r / a)
    cut = knots[:, det:det+1]
    ambiguity = np.minimum(np.minimum(knots, 1 - knots), np.abs(knots - cut))
    target = ambiguity.argmax(1)
    target[ambiguity.max(1) == 0] = (det + 1) % len(a)
    random = rng(seed, 20 + k).integers(len(a) - 1, size=n)
    random += random >= det
    assert np.all((target != det) & (random != det))
    jump = abs(a) * np.linalg.norm(o - o.mean(0), axis=0)
    common = np.minimum(jump[target], jump[random])
    lo = np.where(b.mode[:, None] == 0, cut, 0.)
    hi = np.where(b.mode[:, None] == 0, 1., cut)
    p = np.minimum(knots - lo, hi - knots).clip(min=0)
    # A gate's active bit at the median needs no inverse normal.
    modal = ((lo + hi) / 2 > knots) == (a > 0)
    arms = []
    for arm, i in enumerate((target, random, target, random)):
        dose = .15 * (common / jump[i] if arm >= 2 else np.ones(n))
        if arm >= 2:
            np.testing.assert_allclose(dose * jump[i], .15 * common, atol=1.e-12)
        rank = p.copy()
        rank[ids, i] = -1
        order = np.argsort(-rank, axis=1)
        extra = (rank * jump).argmax(1)
        c = knots[ids, i, None].clip(lo, hi)
        left = b.d[ids, i] * a[i] <= 0
        mid = np.where(left[:, None], (lo + c) / 2, (c + hi) / 2)
        split = (mid > knots) == (a > 0)
        step = a[i] * dose
        def forecasts(d):
            live = d.clip(min=0)
            u = d * modal
            paths = [(u @ o.T).argmax(1)]
            for ix in (None, order[:, :1], extra[:, None], order[:, :3]):
                f = u.copy()
                f[ids, i] = live[ids, i]
                if ix is not None:
                    f[ids[:, None], ix] = live[ids[:, None], ix]
                paths.append((f @ o.T).argmax(1))
            # Refine the rest of the affine map using the side of the original edited gate.
            f = d * split
            f[ids, i] = live[ids, i]
            paths.extend(((f @ o.T).argmax(1), (live @ o.T).argmax(1)))
            return paths
        orig = forecasts(b.d)
        assert np.array_equal(orig[-1], b.win)
        effects = []
        for sign in (-1, 1):
            new = b.d.copy()
            new[ids, i] -= sign * step
            changed = forecasts(new)
            effects.append([metrics(u, v, b.win, changed[-1], b.label, b.rank, dose, jump[i])
                            for u, v in zip(orig, changed, strict=True)])
            # Independent physical drive update into that one receptor.
            r = b.r.copy()
            r[ids, i] -= sign * a[i] * dose
            z = (r + a * b.x).clip(min=0) @ o.T
            np.testing.assert_array_equal(changed[-1], z.argmax(1))
        arms.append(effects)
    return np.array(arms), np.array([np.mean(target == random), np.mean(ambiguity.max(1) == 0)])


def scores(x):
    change, predicted, both, lost, fixed, loses, fixes, wrong, kept, mid, midhit, dose, strength = np.moveaxis(x,-1,0)
    return np.stack([change, predicted, 2 * both / (change + predicted), lost, fixed, loses / lost,
                     fixes / fixed, kept / wrong, midhit / mid, dose, strength], axis=-1)


def report(data, ids):
    values = []
    for panel in range(2):
        for tag, g in zip("AB", GROUPS):
            raw = data[panel, g]
            print("Panel", panel, tag, "target=random, zero-risk fallback", ids[panel, g].mean(0).round(6))
            print("switch predict F1 exact old+new, loss gain recallLoss recallGain sameWrong recallMiddle dose activeNorm")
            for arm, z in zip(ARMS, raw.mean((0, 2))):
                print(arm)
                table(RULES, scores(z))
            print("Target ± direction: switch loss gain for lower and raise")
            print(raw.mean(0)[0, :, -1][:, [0, 3, 4]].round(6))
            if panel == 0:
                m = raw.mean(2)
                t, r, tm, rm = m[:, :, -1, 0].T
                vals = [t, tm]
                dens = [r, rm]
                for u in (0, 2, 3, 4, 5):
                    vals.append(2 * m[:, 0, u, 2])
                    dens.append(m[:, 0, u, 0] + m[:, 0, u, 1])
                values.append((np.column_stack(vals), np.column_stack(dens)))
    # Difference of pooled F1s is evaluated on each paired resample.
    def contrasts(a):
        return np.column_stack((a, a[:, 3] - a[:, 2], a[:, 3] - a[:, 4]))
    ci, q = simultaneous(values, 5513006, contrasts)
    print("Exploratory joint 95%, 20k paired learners PCG64 5513006. z", round(q, 6))
    names = ("switch ratio", "equal ratio", "frozen F1", "mass2 F1", "jump2 F1", "mass4 F1", "split F1",
             "mass2-frozen", "mass2-jump2")
    table([f"{k} {key}" for k in "AB" for key in names], ci)
