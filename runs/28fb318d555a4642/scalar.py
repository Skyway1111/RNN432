"""Do scalar summaries suffice to forecast the layout variance of a particular model?"""
import sys
from time import process_time

import numpy as np

from design import HERE, R, TMP, equal, h, histories, learner, make_grid, solve
from moments import group, stack
from score import load, projections, show
from transfer import label_span

EVAL = list(range(112, 144))
MODES = ("constant", "Bernoulli", "V", "8-row V", "linear", "linear+label", "upper", "complete")
M = 8


def features(p, v, between, label, upper):
    return np.stack([np.ones_like(p), p, v, between, label, p*(1-p), v-upper], axis=-1)


def train():
    fc, obs, oracle = [load(HERE/f"{k}.npz") for k in ("forecast", "trial", "tilt")]
    r = projections(fc)
    y = R*M*obs["m8-nested"][..., 0].var(1, ddof=1)
    x = features(fc["mean"], r["v"], r["between"], oracle["summary"][:, 1, 0],
                 (r["coarse"]+r["pair"])[:, :3].sum(1))
    simple = y.mean()/x[:, [0, 5, 2, 6]].mean(0)
    linear = [np.linalg.lstsq(x[:, :k], y, rcond=None)[0] for k in (4, 5)]
    return simple, linear


def predict(i, fits, n=512):
    simple, linear = fits
    u = histories(i, n, 5527100)
    g = make_grid(u, np.repeat(h.ROLES, n*2, axis=0), h.POWER)
    e, price = solve(learner(i), g)
    f = e.sum(1).reshape(R, 2, n)
    risk, r, (c, d) = group(u, f, M, True)
    label = label_span(c, d, h.POWER)
    x = features(f.mean(), r["v"], r["between"], label, (r["coarse"]+r["pair"])[:3].sum())
    cheap = f[:, 0, :M].var(1, ddof=1).mean()
    predictions = np.r_[simple[:3]*x[[0, 5, 2]], simple[2]*cheap,
                        [x[:len(beta)] @ beta for beta in linear], simple[3]*x[6], risk["nested"]]
    cost = price.reshape(R, 2, n)+h.LINE
    return dict(pred=predictions, x=x, work=h.SETUP+np.array([cost.sum(), cost[:, 0, :8].sum()]))


def test(i, count=1024):
    rng = np.random.default_rng(5527300+i)
    w = learner(i)
    rows = []
    for _ in range(count//32):
        g = equal(rng, M, 32, 'nested')
        e, price = solve(w, g)
        rows.append(np.c_[e.sum(1).reshape(32, -1).mean(1),
                          h.SETUP+(price+h.LINE).reshape(32, -1).sum(1)])
    return np.concatenate(rows)


def score(fc, z):
    a, b = (R*M*x.var(1, ddof=1) for x in np.split(z["trial"][..., 0], 2, axis=1))
    y = R*M*z["trial"][..., 0].var(axis=1, ddof=1)
    preds = fc["pred"]
    loss = (preds-a[:, None])*(preds-b[:, None])
    print("\nNew scalar prediction check on 32 learners, i=112..143. Train i=32..47.")
    print("Target R*m*Var. Mean calibration charge, first eight rows per role, mean layout")
    print(*fc['work'].mean(0).round(1), round(z['trial'][..., 1].mean(), 1))
    print("prediction / observed mean, correlation with noisy layout variance, raw MSE x1e6,",
          "independent-half adjusted MSE x1e6")
    for key, v, l in zip(MODES, preds.T, loss.T):
        cor = np.corrcoef(y, v)[0, 1] if np.ptp(v) else float("nan")
        print(f"{key:13}", *(round(x, 6) for x in
              (v.mean()/y.mean(), cor, np.mean((v-y)**2)*1e6, l.mean()*1e6)))
    print("Adjusted squared-error excess over complete forecast / E[target²]")
    show({key: (loss[:, k]-loss[:, -1], a*b) for k, key in enumerate(MODES[:-1])}, 5528500)
    print("learner, observed, scalar V, upper only, complete")
    for i, row in zip(EVAL, np.c_[y, preds[:, [2, 6, 7]]]):
        print(i, *row.round(6))
    gram = load(HERE/"transfer.npz")["gram"].mean(0)
    print("Recurrent noise control, pooled response cosine with .004a,",
          "clean, R only, readout only, half, other")
    print(*(gram[:, 7]/np.sqrt(gram[7, 7]*gram.diagonal()))[[0, 2, 4, 8, 9]].round(6))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pilot":
        row = predict(2, train(), 64)
        assert row["pred"].shape == (len(MODES),) and np.isfinite(row["pred"]).all()
        assert test(2, 32).shape == (32, 2)
        print("scalar pilot passed")
    elif cmd == "forecast":
        fits = train()
        np.savez(TMP/"scalar-forecast.npz", **stack([predict(i, fits) for i in EVAL]))
    elif cmd == "test":
        for i in (map(int, sys.argv[2:]) if sys.argv[2:] else EVAL):
            np.save(TMP/f"scalar-{i}.npy", test(i))
            print("variance transfer", i, round(process_time(), 3), flush=True)
    elif cmd == "pack":
        np.savez_compressed(TMP/"scalar-test.npz", trial=np.stack([np.load(TMP/f"scalar-{i}.npy") for i in EVAL]))
    elif cmd == "score":
        score(load(HERE/"scalar-forecast.npz"), load(HERE/"scalar-test.npz"))
