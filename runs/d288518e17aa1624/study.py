"""Read-only replay. Each array has independent panel and learner axes first."""
import hashlib
import sys

import numpy as np

import affine
import certificate
import decoder
import factors
import fit
import intervene
import report
import rescue
import sweep
import transport
from decoder import ROOT, network, rng


PANELS = {
    "counts": f"Registered exchange and choices. {decoder.SEEDS} + j, 4096 quartets streams 0/1, 8192 iid streams 2/3.",
    "factors": f"Exploratory transfers. {factors.SEEDS} + j, 4096 fit, 2048 recipient and donor, streams 0/1/2.",
    "transport": f"Exploratory swaps. {transport.SEEDS} + j, streams 0/1 test/calibration, 4096 each.",
    "fit": f"Exploratory fixed maps. {fit.SEEDS} + j, streams 0/1 train {fit.N} test 4096, L2 {fit.LAM}.",
    "sweep": f"Exploratory integration. {sweep.SEEDS} + j, stream 0, 4096 iid prefixes, |last| <= 12.",
    "rescue": f"Exploratory recovery. {rescue.SEEDS} + j, 4096 iid, streams 0/1 first and last redraw.",
    "intervene": f"Exploratory shifts ±.15. {intervene.SEED} + j, 4096 iid streams 10/11, random 20/21.",
    "certificate": "Exploratory CDF bounds. 5519400 + j, 4096 iid streams 2/3, random gates 12/13.",
    "routing": "Exploratory ablations. 5519400 + j, 4096 iid, streams 4/5.",
    "compiled": "Literal best-cut check on the same ablation panels. 5519400 + j, streams 4/5.",
    "affine": "Exploratory compiled maps. 5519400 + j, 4096 iid, streams 0/1, W/F paired.",
}


def main():
    mode, *parts = sys.argv[1:]
    assert mode in ("quick", "verify", "report")
    assert set(parts) <= set(PANELS)
    weights = decoder.models()
    print("pulse-growth ordinary 16..191 and paired-ranks N 0..127. W/F updates 16384/1048576.")
    print("SHA256 float64", hashlib.sha256(weights.tobytes()).hexdigest())
    models = [network(w) for w in weights[:, 1]]
    if mode != "report":
        from az import zoo
        models.extend(zoo.checkpoint(j, 2 ** 30, (4, 3)) for j in range(5))

    def use(name):
        return not parts or name in parts

    def check(name, keys, fn, summary, small=False):
        if not use(name):
            return
        print("\n", name, "PCG64", PANELS[name], flush=True)
        with np.load(ROOT / (name + ".npz")) as f:
            assert set(keys.split()) == set(f.files)
            saved = tuple(f[key] for key in keys.split())
        if mode != "report":
            ids = [0, 175, 176, 303] if mode == "quick" else list(range(304))
            if small:
                ids += list(range(304, 309))
            for k in (0, 1):
                for j in ids:
                    vals = fn(k, j, models[j])
                    for key, a, b in zip(keys.split(), vals, saved, strict=True):
                        if name == "fit" and key == "logs":
                            # Solver iteration counts depend on the BLAS and SciPy versions.
                            assert not a[:, :, 0].any()
                        elif name == "sweep" or key in ("coverage", "rates"):
                            np.testing.assert_allclose(a, b[k, j], rtol=1.e-9, atol=1.e-10)
                        else:
                            np.testing.assert_array_equal(a, b[k, j])
            print("Verified", name, len(ids), "learners x 2 panels", file=sys.stderr, flush=True)
        summary(*saved)

    check("counts", "order decision edit ids",
          lambda k,j,w: decoder.experiment(network(weights[j, 0]), w, decoder.SEEDS[k]+j), report.report)
    check("factors", "transfer scores", lambda k,j,w: factors.experiment(w, factors.SEEDS[k]+j, 2048),
          lambda *x: factors.report(x, 2048))
    check("transport", "full edits pairs", lambda k,j,w: transport.choices(w, transport.SEEDS[k]+j, 4096),
          lambda *x: transport.report(x, 4096))
    check("fit", "scores logs", lambda k,j,w: fit.estimate(w, fit.SEEDS[k]+j), fit.report)
    if use("sweep") and mode != "report":
        integrate = sweep.kernel()
    check("sweep", "estimates order", lambda k,j,w: sweep.evaluate(integrate, w, sweep.SEEDS[k]+j, 4096),
          sweep.report, small=True)
    check("rescue", "winners motion coverage", lambda k,j,w: rescue.sample(w, rescue.SEEDS[k]+j, 4096),
          lambda *x: rescue.report(x), small=True)
    check("intervene", "rates ids", lambda k,j,w: intervene.evaluate(w, intervene.SEED+j, k, 4096), intervene.report)
    if use("affine") and mode != "report":
        with np.load(ROOT / "rescue.npz") as f, np.load(ROOT / "intervene.npz") as g:
            reference = f["winners"][0], g["rates"][0]

    def fresh(k, j, w):
        if k == 0:
            affine.check(w, j, reference)
        x = rng(5519400+j, k).normal(size=(4096, 10))
        a, b = (affine.fresh(net, x) for net in (network(weights[j, 0]), w))
        return tuple(np.stack(v) for v in zip(a, b, strict=True))
    check("affine", "counts bits", fresh, affine.report)
    check("certificate", "rates", lambda k,j,w: (certificate.measure(w, j, k),), certificate.report)
    check("routing", "rates", lambda k,j,w: (certificate.routing(w, j, k),), certificate.routing_report)
    check("compiled", "counts", lambda k,j,w: (certificate.compiled(w, j, k),), certificate.compiled_report)


if __name__ == "__main__":
    main()
