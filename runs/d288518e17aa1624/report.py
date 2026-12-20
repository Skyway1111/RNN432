"""All rates pool equal-sized learner panels. Conditional rates use ratios of totals."""
import numpy as np

from decoder import BANDS, DEC, DSTAT, EDIT, ESTAT, GROUPS, ORDER, ORDSTAT, rng

CLAIMS = ("H donor loss (abs<.04)", "H donor flip (>.075)", "L donor loss (>.09)",
          "H mean flip (<.08)", "H mean keeps native failure (<.70)", "iid mean mismatch (>.10)",
          "iid mean keeps wrong (<.60)", "iid pulse over pooled (>.04)", "iid pulse mismatch (>.04)",
          "1 patch over pulse (>.01)", "1 patch over uniform (>.005)", "edit pulse F1 (>.75)")


def primary(x, d, e):
    def order(key, metric="correct", tail=0):
        return x[:, ORDER.index(key), tail, ORDSTAT.index(metric)]

    def iid(key, metric="agree"):
        return d[:, DEC.index(key), 0, DSTAT.index(metric)]

    def edit(metric):
        return e[:, EDIT.index("pulse"), ESTAT.index(metric)]

    m = iid("native", "mass")
    n = m / 2
    num = [order("F") - order("donor"), order("donor", "disagree"),
           order("F", tail=1) - order("donor", tail=1), order("mean", "disagree"),
           n - order("F") - order("mean", "fixed"), m - iid("mean"), iid("mean", "same_wrong"),
           iid("pulse") - iid("pooled"), m - iid("pulse"), iid("restore") - iid("pulse"),
           iid("restore") - iid("uniform"), 2 * edit("exact_chg")]
    den = [n] * 4 + [n - order("F"), m, iid("native", "wrong"), m, m, m, m, edit("pred_switch") + edit("switch")]
    return np.column_stack(num), np.column_stack(den)


def simultaneous(values, seed, transform=lambda x: x):
    points, samples = [], []
    for k, (num, den) in enumerate(values):
        n = len(num)
        w = rng(seed, k).multinomial(n, np.full(n, 1 / n), size=20000)
        points.extend(transform(num.sum(0, keepdims=True) / den.sum(0, keepdims=True))[0])
        samples.append(transform((w @ num) / (w @ den)))
    p = np.array(points)
    v = np.column_stack(samples)
    se = v.std(0, ddof=1)
    z = np.quantile(np.max(np.abs((v - p) / se), axis=1), .95)
    return np.column_stack((p, p - z * se, p + z * se)), z


def table(labels, x, digits=6):
    for key, row in zip(labels, x, strict=True):
        print(f"{key:<18s}", " ".join(f"{y:.{digits}f}" for y in row))


def metrics(x):
    total, hit, same, wrong, keep, fix, lose, earlier, last = x.T
    assert np.allclose(hit - total + wrong, fix - lose)
    assert np.allclose(same, total - wrong - lose + keep)
    return np.column_stack((hit / total, same / total, keep / wrong, fix / wrong, lose / total,
                            earlier / total, last / total))


def f1(e):
    pred, real, right, agree, cost, gain, loss_hit, gain_hit = e.T
    return np.column_stack((pred, real, right, 2 * right / (pred + real), agree, cost, gain,
                            loss_hit / cost, gain_hit / gain))


def extra(order, dec, edit, ids):
    size = dec[0, 0, 0, 0]
    q = order.mean(0) * 2 / size
    print("Swap order. For each tail:", *ORDSTAT)
    table(ORDER, q.reshape(len(ORDER), -1))
    t = order[:, 0, 0, 0] / (size / 2)
    h = (order[:, 0, 0, 0] - order[:, 1, 0, 0]) / (size / 2)
    gross = order[:, 1, 0, 3] / (size / 2)
    print("H native / signed donor loss / donor gross learner quantiles [0 .1 .5 .9 1]")
    print(np.quantile([t, h, gross], [0, .1, .5, .9, 1], axis=1).T.round(6))
    print("H donor improves / tied / worse; absolute loss and |loss|/gross",
          int((h < 0).sum()), int((h == 0).sum()), int((h > 0).sum()),
          round(abs(h).mean(), 6), round(abs(h).mean() / gross.mean(), 6))
    print("H donor failure retention, L donor failure retention",
          np.round(1 - q[1, :, 2] / (1 - q[0, :, 0]), 6))
    print("Native H-L gain in F minus sum of single W->F substitutions",
          (q[0, :, 0] + q[-3, :, 0] - q[-1, :, 0] - q[-2, :, 0]).round(6))
    for j, band in enumerate(BANDS):
        d = dec[:, :, j].sum(0)
        print("Winners", band, "N", int(d[0, 0]), "native errors", int(d[0, 3]),
              "task agreement sameWrong/errors fixes/errors breaks/N earlierAgreement lastWinBitAgreement")
        table(DEC, metrics(d))
    print("Pulse threshold mismatch, pulse high, true high, native multiway tie frequencies:",
          (ids[:, 4:].mean(0) / size).round(7))
    print("Patch=edit, patch=detector, pulse=edit, patch=scale counts:",
          [int((ids[:, i] == ids[:, j]).sum()) for i, j in ((1, 3), (1, 0), (0, 3), (1, 2))])
    print("Intervention predSwitch switch exactChange F1 agree loss gain exactLost/loss exactGained/gain")
    table(EDIT, f1(edit.mean(0) / size))


def report(order, dec, edit, ids):
    for panel in range(2):
        print("Panel", panel)
        values = [primary(order[panel, g], dec[panel, g], edit[panel, g]) for g in GROUPS]
        if panel == 0:
            ci, z = simultaneous(values, 5513000)
            print("PCG64 5513000 spawn streams 0,1. Paired 20k learner bootstrap max-|t| 95% across both cohorts.",
                  "Multiplier", round(z, 6))
        else:
            ci = np.concatenate([a.sum(0) / b.sum(0) for a, b in values])[:, None]
        table([f"{tag} {claim}" for tag in "AB" for claim in CLAIMS], ci)
        for tag, g in zip("AB", GROUPS, strict=True):
            print("Panel", panel, "cohort", tag)
            if panel == 0:
                extra(order[panel, g], dec[panel, g], edit[panel, g], ids[panel, g])
            else:
                d = dec[panel, g].sum(0)
                print("Repeat task agreement sameWrong/errors fixes/errors breaks/N earlierAgreement lastWinBitAgreement")
                table(DEC, metrics(d[:, 0]))
                print("Repeat H/M/L triplets (task agreement sameWrong/errors)")
                table(DEC, np.hstack([metrics(d[:, j])[:, :3] for j in range(1, 4)]))
                print("Repeat native/donor/mean H+L order correct lost fixed disagree")
                table(ORDER[:3], (order[panel, g, :3, :, :4].mean(0) / 4096).reshape(3, -1))
