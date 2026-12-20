"""Use the sealed U estimator on a new flat W0 and optional Gaussian input queries."""
from functools import lru_cache
import argparse
import time
import numpy as np

from behavior import EYE, forward, own
from design import batches, grid, run
from paths import CUTS, IDX, ROOT
from weights import BLOCKS, panel as movement
from uncertainty import variances


@lru_cache
def quadrature():
    return batches("U", grid("U"))


def decisions(x, virtual, dev, law):
    """Probability of the future learner's choice, not its internal softmax."""
    order = x.argsort(axis=1)
    basis = (np.full(x.shape, .1), *(EYE[order[:, i]] for i in (-2, -1, -3)))
    for j, w in enumerate(virtual):
        marg = np.stack([forward(v, x) for v in dev[:, j]]).astype("f4")
        z = forward(w, x).astype("f4")
        b = sum(q*c for q, c in zip(basis, law[j,:4]))
        b += sum(q.mean(0)*c for q,c in zip(own(marg), law[j,4:9]))
        yield b+sum(q*c for q,c in zip(own(z), law[j,9:]))


def forecast(initial, x=None):
    """Ages are updates. Increments are estimated directly over the preceding interval."""
    w0 = np.asarray(initial, np.float32)
    if w0.shape != (432,) or not np.isfinite(w0).all():
        raise ValueError("expected 432 finite initial weights in input, recurrent, readout order")
    p = run(w0, quadrature(), "U")[IDX].astype(float)
    d = movement(w0[None].astype(float), p[None])[0]
    with np.load(ROOT/"advice.npz") as f:
        beta, shrink = f["beta"], f["shrink"]
        out = np.empty_like(d)
        for j in range(len(CUTS)):
            for k, sl in enumerate(BLOCKS):
                X = np.stack([np.ones_like(w0[sl]), w0[sl], *d[:j+1,0,sl]])
                out[j, :2, sl] = beta[j, k, :, :j+3] @ X
                out[j, 2:, sl] = d[j, 2:, sl]*shrink[j, k, :, None]
        scale = np.sqrt(variances(w0[None], d[None,:,:2])["both"][0])
        result = dict(ages=CUTS, weights=w0+out[:,0], increment=out[:,1], m=out[:,2],
                      weight_rms_error=scale[:,0], increment_rms_error=scale[:,1],
                      v=out[:,3].clip(0), virtual_weights=p[:,0])
        if x is not None:
            x = np.asarray(x, float)
            if x.ndim != 2 or x.shape[1] != 10 or not np.isfinite(x).all():
                raise ValueError("expected finite queries of shape (rows,10)")
            prob = np.stack(list(decisions(x, p[:,0], f["dev"], f["law"])))
            result.update(prob=prob, choice=prob.argmax(-1),
                          error=1-prob[:, np.arange(len(x)), x.argsort(1)[:, -2]])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("initial", help="flat W0 .npy")
    p.add_argument("output", help="forecast .npz")
    p.add_argument("--queries", help="optional n-by-10 .npy")
    args = p.parse_args()
    t = time.process_time()
    np.savez(args.output, **forecast(np.load(args.initial), np.load(args.queries) if args.queries else None))
    print("forecast CPU (including grid)", time.process_time()-t)
