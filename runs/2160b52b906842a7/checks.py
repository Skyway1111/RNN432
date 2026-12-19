"""Independent Torch forward, direct activation edits and hidden-coordinate changes."""
import numpy as np

from cases import CUTS, Model, models, quartets
from edits import Eval, split_order


def check(seed=470999, size=256):
    import torch
    from az.model import W, logits, load
    from az.zoo import checkpoint

    print(f"torch {torch.__version__} CPU threads={torch.get_num_threads()} seed={seed} N={size}")
    assert torch.get_num_threads() <= 2
    for n, k in CUTS:
        c = quartets(n, k, size, seed)
        worst = np.zeros(4)
        disagreements = ambiguous = 0
        for name, m in models(n):
            ref = load(name) if name == "example" else checkpoint(int(name[1]), 2**30, (len(m.wi), n))
            for x, y in zip(m, ref):
                assert np.array_equal(x, y)
            z = logits([W(*m)], torch.tensor(c.x.reshape(1,-1,n))).numpy().reshape(c.x.shape)
            e = Eval(m, c)
            order = np.arange(m.wi.size)[::-1]
            a = 2. ** ((7*order) % 17 - 8)
            mm = Model(m.wi[order]*a, m.wh[order][:,order] * a[:,None] / a, m.wo[:,order] / a)
            other = Eval(mm, c)
            for key in ("prod", "path", "calI", "rmsP", "rmsO"):
                np.testing.assert_allclose(other.scores()[key], e.scores()[key][order], atol=1e-9)
            worst[0] = max(worst[0], np.max(abs(e.z-z)))
            worst[1] = max(worst[1], np.max(abs(e.z-other.z)))
            if k == n-1:
                bound = abs(m.wo[c.a]-m.wo[c.b]) * abs(m.wi) * (c.x[:,0,0,-1]-c.x[:,1,0,-1])[:,None]
                worst[2] = max(worst[2], np.max(abs(e.contrib) - bound))
            h = m.forward(c.x)
            masks = [*np.eye(len(m.wi), dtype=bool), m.wi>0, m.wi<0]
            for mask in masks:
                erasure = h.copy()
                erasure[..., mask] = h.mean(2, keepdims=True)[..., mask]
                j = (h[:,0,0] + h[:,1,1] - h[:,0,1] - h[:,1,0])[:,mask] / 4
                d = e.order(mask)
                pure, sham = split_order(d)
                np.testing.assert_allclose(d, other.order(mask[order]), atol=1e-9)
                for offset, delta in ((None,d), ((1,-1), pure), ((1,1), sham), ((-1,-1), -sham)):
                    edited = erasure if offset is None else h.copy()
                    if offset is not None:
                        for branch, t in enumerate(offset):
                            edited[:,branch,0,mask] -= t*j
                            edited[:,branch,1,mask] += t*j
                    direct, indirect = edited @ m.wo.T, e.edited(delta)
                    worst[3] = max(worst[3], np.max(abs(direct-indirect)))
                    diff = direct.argmax(-1) != indirect.argmax(-1)
                    disagreements += diff.sum()
                    if diff.any():
                        gap = np.sort(direct[diff], axis=-1)
                        ambiguous += np.sum(gap[:,-1]-gap[:,-2] < 1e-9)
        print(n, k, "max abs Torch,rescale,bound excess,direct edit errors",
              [f"{v:.3g}" for v in worst], "edited argmax disagreements/near ties", disagreements, ambiguous)
        assert worst.max() < 1e-9 and disagreements == ambiguous


if __name__ == "__main__":
    check()
