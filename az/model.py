"""The 2nd-argmax RNNs: weights, forward pass, and the noisy-model suite.

h_0 = 0, h_{t+1} = ReLU(Wh h_t + Wi x_t), logits = Wo h_n, x ~ N(0, I_n).
Width 16 weights come from data/models.npz, converted from ARC's public bucket
gs://arc-ml-public/alg/ (example = one_layer_16_hidden_94_acc_2nd_argmax.pth,
sK = zoo/2nd_argmax_16_10_1073741824_K.pth).
"""
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch as th

DATA = Path(__file__).resolve().parent.parent / "data"
NAMES = ("example", "s0", "s1", "s2", "s3", "s4")
N_IN, D_HID = 10, 16
SAMPLE_OPS = N_IN * D_HID * (D_HID + 1) + N_IN * D_HID  # multiply-adds per forward pass


class W(NamedTuple):
    Wi: np.ndarray  # (d,)
    Wh: np.ndarray  # (d, d)
    Wo: np.ndarray  # (n, d)


def load(name: str) -> W:
    with np.load(DATA / "models.npz") as z:
        return W(z[f"{name}.Wi"], z[f"{name}.Wh"], z[f"{name}.Wo"])


def integer_logits(w: W, x: np.ndarray):
    """Exact numerators and common denominator for integer inputs and stored dyadic weights."""
    if not np.issubdtype(x.dtype, np.integer) or x.ndim != 2 or x.shape[1] != len(w.Wo):
        raise ValueError("expected rows of integer inputs of the model's length")
    base = max(float(v).as_integer_ratio()[1] for p in w for v in p.flat)
    wi, wh, wo = [(p*base).astype(np.int64).astype(object) for p in w]
    for p, q in zip((wi, wh, wo), w):
        np.testing.assert_array_equal(np.array(p, dtype=float)/base, q)
    h = np.zeros((len(x), len(wi)), dtype=object)
    for t, v in enumerate(x.astype(object).T):
        h = np.maximum(h @ wh.T + v[:, None]*base**t*wi, 0)
    return h @ wo.T, base**(x.shape[1]+1)


def noisy(w: W, sigma: float, k: int, seed: int) -> list[W]:
    """k copies of w with i.i.d. N(0, sigma^2) added to every weight (ARC's MSE protocol)."""
    rng = np.random.default_rng(seed)
    return [W(*(a + sigma * rng.standard_normal(a.shape) for a in w)) for _ in range(k)]


def logits(ws: list[W], x: th.Tensor) -> th.Tensor:
    """Logits (B, N, n) of B models on inputs x (B, N, n), batched on x's device."""
    Wi, Wh, Wo = (th.tensor(np.stack(a), dtype=x.dtype, device=x.device) for a in zip(*ws))
    if x.shape[-1] != Wo.shape[-2]:
        raise ValueError("input length must match readout rows")
    h = th.zeros(*x.shape[:2], Wi.shape[1], dtype=x.dtype, device=x.device)
    for t in range(Wo.shape[-2]):
        h = th.relu(th.einsum("bnj,bij->bni", h, Wh) + x[..., t, None] * Wi[:, None])
    return th.einsum("bnj,bij->bni", h, Wo)


def trace(w: W, x: th.Tensor, jacobian: bool = False):
    """One model on x (N, n): logits (N, n), pre-activations (N, n, d), and d logits / dx (N, n, n) if asked."""
    Wi, Wh, Wo = (th.tensor(a, dtype=x.dtype, device=x.device) for a in w)
    if x.shape[-1] != len(Wo):
        raise ValueError("input length must match readout rows")
    h = th.zeros(len(x), len(Wi), dtype=x.dtype, device=x.device)
    J = th.zeros(len(x), len(Wi), len(Wo), dtype=x.dtype, device=x.device) if jacobian else None
    pre = []
    for t in range(Wo.shape[-2]):
        z = h @ Wh.T + x[:, t, None] * Wi
        pre.append(z)
        on = (z > 0).to(x.dtype)
        if jacobian:
            J = th.einsum("ij,njk->nik", Wh, J)
            J[:, :, t] += Wi
            J = J * on[:, :, None]
        h = z * on
    return h @ Wo.T, th.stack(pre, 1), (th.einsum("oi,nik->nok", Wo, J) if jacobian else None)


def correct(ws: list[W], x: th.Tensor) -> th.Tensor:
    """(B, N) bool: model predicts the position of the second-largest input."""
    return logits(ws, x).argmax(-1) == x.argsort(-1)[..., -2]


def accuracy(ws: list[W], n: int, seed: int, chunk: int = 2**20) -> np.ndarray:
    """Sampled accuracy of each model on n Gaussian inputs (float64, GPU if available)."""
    dev = "cuda" if th.cuda.is_available() else "cpu"
    g = th.Generator(device=dev).manual_seed(seed)
    hits = th.zeros(len(ws), dtype=th.float64, device=dev)
    with th.no_grad():
        for start in range(0, n, chunk):
            m = min(chunk, n - start)
            x = th.randn(len(ws), m, len(ws[0].Wo), generator=g, device=dev, dtype=th.float64)
            hits += correct(ws, x).sum(1)
    return (hits / n).cpu().numpy()
