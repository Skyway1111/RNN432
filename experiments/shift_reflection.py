"""When does the learned decision stop depending on the common offset?
Finding: research/findings/sizes.md
"""
import torch as th

from az.model import logits, trace
from az.zoo import FILES, SEEDS, SEQS, checkpoint


def measure(size, count=2**16):
    d, n = size
    x = th.randn(count, n, generator=th.Generator().manual_seed(432), dtype=th.float64)
    y = x - 2 * x.mean(-1, keepdim=True)
    target = x.argsort(-1)[:, -2]
    assert th.equal(target, y.argsort(-1)[:, -2])
    pairs = th.cat((x, y)).expand(len(SEEDS), -1, -1)
    print(f"M_{d},{n}  samples={count}  columns s0..s4, first accuracy then disagreement")
    for step in SEQS:
        ws = [checkpoint(s, step, size) for s in SEEDS]
        z = logits(ws, pairs)
        for i, w in enumerate(ws):
            direct, _, jac = trace(w, x[:64], jacobian=True)
            th.testing.assert_close(direct, z[i, :64])
            th.testing.assert_close(direct, (jac @ x[:64, :, None]).squeeze(-1))
        a, b = z.argmax(-1).chunk(2, dim=1)
        stats = th.cat([(a == target).double().mean(1), (a != b).double().mean(1)])
        print(f"{step:10}", " ".join(f"{v:.6f}" for v in stats))


if __name__ == "__main__":
    th.set_num_threads(2)
    for size in FILES:
        measure(size)
