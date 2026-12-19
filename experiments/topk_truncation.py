"""Does replacing lower ranks preserve the model's chosen class, including its mistakes?

Finding: research/findings/linearity.md
"""
import torch as th

from az.model import load, logits
from experiments.common import DEV, ranks


def report(n, seed):
    names = ("example", "s0", "s2")
    ws = [load(name) for name in names]
    x = th.randn(n, 10, generator=th.Generator().manual_seed(seed), dtype=th.float64)
    print(f"CPU torch seed={seed}, n={n}, original labels throughout, forward={DEV}")

    def predict(inputs):
        return logits(ws, inputs.expand(len(ws), -1, -1)).argmax(-1)

    edits = [(k, mode) for k in (2, 3, 4, 5, 6, 8) for mode in ("zero", "minus10")]
    counts = th.zeros(len(edits), len(ws), 5, dtype=th.long, device=DEV)
    for batch in x.split(16384):
        original = batch.to(DEV)
        pos, _ = ranks(original)
        rank, y = pos.argsort(-1), pos[:, 1]
        full = predict(original)
        hit = full == y
        for record, (k, mode) in zip(counts, edits):
            changed = th.where(rank >= k, 0. if mode == "zero" else original - 10, original)
            pred = predict(changed)
            same = pred == full
            record += th.stack([hit, pred == y, same, (pred == y) == hit, same & ~hit], -1).sum(1)

    print("model k mode original_acc edit_acc same_class same_correctness same_class_given_wrong")
    for j, name in enumerate(names):
        for (k, mode), values in zip(edits, counts[:, j].cpu().tolist()):
            rates = [a/n for a in values[:4]] + [values[4]/(n-values[0])]
            print(name, k, mode, *(f"{v:.6f}" for v in rates))


if __name__ == "__main__":
    report(2**21, 9)
