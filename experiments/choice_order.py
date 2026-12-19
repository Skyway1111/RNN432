"""What interaction order is necessary to match neural choices, including their mistakes?

Finding: research/findings/choices.md
"""
from itertools import product

import numpy as np
import torch

from az.field import pack
from az.model import integer_logits, load
from az.zoo import SEEDS, SEQS, checkpoint, initialize

# Each pair of values denotes one independent switch. Coordinates in their original order.
BOXES = {
    "example": (170, (-36, 93), (-497, 25), 169, 134, 129, -24, (184, -139), -115, -74),
    "s0": (-7, (-11, -31), (22, -5), -20, -26, -9, (-5, 21), -17, -11, -33),
    "s1": ((28, 30), -26, -6, (26, 8), 4, (26, 3), 28, 10, 25, 23),
    "s2": ((32, 35), 6, 8, (8, 36), -2, 20, -9, -60, 34, (81, 31)),
    "s3": ((79, -126), 40, -6, 26, 99, (-96, 82), 32, 100, (161, 94), 32),
    "s4": (-13, (-20, 0), (-4, 0), 0, (5, 10), 5, -26, 10, 4, -30),
    "small1": ((-1, -4), (-2, -5), (-6, 26)),
}


def corners(box):
    return np.array(list(product(*(v if isinstance(v, tuple) else [v] for v in box))))


@torch.no_grad()
def certify(w, x):
    z, den = integer_logits(w, x)
    m = np.sort(z, axis=1)
    gap = m[:, -1]-m[:, -2]
    parity = np.array([i.bit_count() % 2 for i in range(8)])
    y = z.argmax(1)
    assert x.shape[0] == 8 and len(np.unique(x, axis=0)) == 8
    assert y[0] != y[1] and np.array_equal(y, y[parity]) and min(gap) > 0
    net = initialize(0, (len(w.Wi), len(w.Wo))).double()
    torch.nn.utils.vector_to_parameters(torch.tensor(pack(w)), net.parameters())
    logits = net[1](net[0](torch.tensor(x[:, :, None], dtype=torch.float64))[1][0]).numpy()
    np.testing.assert_allclose(logits, np.array(z, dtype=float)/float(den), atol=1e-8, rtol=1e-12)
    np.testing.assert_array_equal(logits.argmax(1), y)
    return y, min(gap)/den


def order(w):
    n = len(w.Wo)
    x = np.array(list(product([-1, 1], repeat=n)))
    z, den = integer_logits(w, x)
    signs = np.array([(-1)**i.bit_count() for i in range(len(x))])
    margin = signs @ z
    spread = max(margin)-min(margin)
    assert spread > 0
    return spread/den


def run():
    print("Positions start at zero. Exact strict parity on all eight sequences, checked with Torch.")
    print("model choices, min gap rounded, selected positions at all saved checkpoints")
    for name, box in BOXES.items():
        x = corners(box)
        size = (4, 3) if len(box) == 3 else (16, 10)
        w = checkpoint(1, SEQS[-1], size) if len(box) == 3 else load(name)
        y, gap = certify(w, x)
        print(name, *y, f"min {gap:.9f}")
        if name != "example":
            for t in SEQS:
                v = checkpoint(int(name[-1]), t, size)
                z, _ = integer_logits(v, x)
                best = z.argmax(1)
                print(name, t//1024, *best, "same", (y == best).sum())
    print("Alternating sum of logits on the full sign grid. Output range, positive by exact arithmetic.")
    print("checkpoint updates", np.array(SEQS)//1024)
    for size in [(2, 2), (4, 3), (16, 10)]:
        for s in SEEDS:
            print(size, s, *(f"{order(checkpoint(s, t, size)):.8g}" for t in SEQS))
    print("example", order(load("example")))


if __name__ == "__main__":
    run()
