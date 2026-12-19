"""Does the strongest delayed pulse signal make its edge unusually important?
Finding: research/findings/assignment.md
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from az import field, impulse, panel, roles
from az.estimators import refine
from az.model import SAMPLE_OPS
from experiments.gate_overlap import Paired

DATA = Path(__file__).resolve().parents[1]/"results/experiments/matched_edits.npz"
CAP = 900000 << np.arange(4)
N = 2**19
FEATURES = ("RMS", "pulse", "direct", "propagated", "open")


def design(flat, i):
    a, r, _ = w = field.unpack(flat, 16, 10)
    c, _ = roles.pulse_pair(w)
    x = np.random.default_rng([3420001, i]).normal(size=(4096, 10))
    h = field.states(w, x)[0]
    past = h[1:-1]
    power = np.sqrt(np.mean(impulse.pulse(w)[1][1:]**2, 0))*abs(r[c])
    rank = np.argsort(-power, kind="stable")
    row = rank[rank != c]
    rms = np.sqrt(np.mean(past[..., row]**2, (0, 1)))
    assert c >= 0 and rms.min() > 0
    z = past[..., row]/rms
    theta = -(past @ r[c])/a[c]
    density = np.exp(-.5*theta**2)/np.sqrt(2*np.pi)
    direct = np.mean(z*density[..., None], (0, 1))
    opened = np.mean(z*ndtr(-theta)[..., None], (0, 1))

    # Propagate a unit perturbation to each candidate edge through the unedited gates.
    response = np.zeros((len(x), 16, 15))
    flux = np.zeros(15)
    for t in range(9):
        response = r @ response
        response[:, c] += z[t]
        flux += np.mean(abs(response[:, c])*density[t, :, None], 0)/9
        response *= h[t+2, :, :, None] > 0
    signals = np.stack([rms, power[row], direct, flux, opened])
    amp = a[c]*(1/rms)
    dose = np.stack([np.full(15, .05*amp[0]), .01*amp, .05*amp])
    models = np.broadcast_to(flat, (91, 432)).copy()
    col = 16+16*c+np.tile(np.repeat(row, 2), 3)
    models[1+np.arange(90), col] += np.repeat(dose.ravel(), 2)*np.tile([1, -1], 45)
    return models, c, row, dose, signals


def reference(models, i):
    counts = np.zeros((2, len(models), 4), np.int32)
    for j in range(2):
        rng = np.random.default_rng([3420002, i, j])
        for _ in range(N//16384):
            y, truth = panel.choices(models, rng.normal(size=(8192, 10)))
            hit = y == truth
            for k, flag in enumerate((hit, hit & ~hit[0], ~hit & hit[0], y != y[0])):
                counts[j, :, k] += flag.sum(1).astype(np.int32)
    return counts


def replay(d, i, check=False):
    index = i-48
    assert 48 <= i < 192
    models, c, row, dose, signals = design(panel.terminals()[i], i)
    assert c == d["c"][index]
    np.testing.assert_array_equal(row, d["r"][index])
    np.testing.assert_allclose(dose, d["dose"][index], atol=1e-13)
    np.testing.assert_allclose(signals, d["signals"][index], atol=1e-12)
    if check:
        return
    for j, cap in enumerate(CAP):
        est, work = np.array([refine.estimate(field.unpack(w, 16, 10), int(cap)) for w in models]).T
        np.testing.assert_allclose(est, d["pred"][index, :, j], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(work, d["cost"][index, :, j])
    np.testing.assert_array_equal(reference(models, i), d["counts"][index])
    print("Verified all 90 edits, base model, forecasts and paired counts at seed", 2160000+i)


def concord(a, b):
    i, j = np.triu_indices(15, 1)
    return .5+.5*np.sign((a[..., i]-a[..., j])*(b[..., i]-b[..., j]))


def score(d):
    np.testing.assert_array_equal(d["seed"], np.arange(2160048, 2160192))
    assert (d["cost"] <= CAP).all() and SAMPLE_OPS == 2880
    n = len(d["seed"])
    ci = Paired(n, np.random.default_rng(3420003))

    def group(x):
        return x[:, 1:].reshape(n, 3, 15, 2, *x.shape[2:])

    hit, gain, loss, changed = (d["counts"].sum(1)/N).transpose(2, 0, 1)
    np.testing.assert_array_equal(hit[:, :1]-hit, loss-gain)
    assert np.all(gain+loss <= changed)
    effect, flip = group(loss-gain), group(gain+loss)
    prediction = group(d["pred"][:, :1]-d["pred"])
    var = (flip-effect**2)*(N/(N-1))
    mse = (prediction-effect[..., None])**2-var[..., None]/N
    ratios = []
    for t, label in enumerate(["equal coefficients", "matched .01", "matched .05"]):
        print(label)
        q = flip[:, t].mean(-1)
        ratios.append(ci.ratio(q[:, 0], q[:, 8:]))
        ci.show("focal / weakest seven", ratios[-1])
        print("feature, agreement on correctness flips and mean accuracy drop")
        target = effect[:, t].mean(-1)
        for name, v in zip(FEATURES, d["signals"].transpose(1, 0, 2)):
            print(name, np.round([concord(q, v).mean(), concord(target, v).mean()], 5))
        for k, cap in enumerate(CAP):
            ci.show(f"MSE / paired iid at {cap}", ci.ratio(mse[:, t, :, :, k], var[:, t]/(cap//SAMPLE_OPS)))
        ci.show("MSE / no change at 7200000", ci.ratio(mse[:, t, :, :, -1], effect[:, t]**2-var[:, t]/N))
        ci.show("accuracy drop order at 7200000", ci.mean(concord(target, prediction[:, t, :, :, -1].mean(-1))))
    ci.show("raw minus matched .05 ratio", ratios[0]-ratios[2])


if __name__ == "__main__":
    with np.load(DATA) as z:
        data = dict(z)
    if "--check" in sys.argv:
        for i in range(48, 192):
            replay(data, i, True)
        print("Verified all 144 designs.")
    elif len(sys.argv) == 3 and sys.argv[1] == "--replay":
        replay(data, int(sys.argv[2]))
    else:
        score(data)
