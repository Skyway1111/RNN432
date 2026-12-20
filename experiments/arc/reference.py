"""Independent normal reference for accuracy and paired accuracy changes."""

import numpy as np

from az import model, panel

from .cohorts import ref_key

BLOCK = 4096


def independent(w, x):
    """PyTorch double recurrence with a separate top-two sort."""
    import torch

    t = torch.from_numpy(x)
    ws = [model.W(a[:16], a[16:272].reshape(16, 16), a[272:].reshape(10, 16)) for a in w]
    logits = model.logits(ws, t.expand(len(ws), -1, -1))
    return logits.argmax(-1).numpy(), t.topk(2).indices[:, -1].numpy()


def reference(w, uid, n, verify=False):
    if n % (2 * BLOCK):
        raise ValueError("need complete halves")
    scores = np.zeros((2, len(w), 3), np.int64)
    for j in range(2):
        rng = np.random.default_rng(ref_key(uid, j))
        for k in range(n // (2 * BLOCK)):
            x = rng.standard_normal((10, BLOCK)).T
            pred, y = panel.choices(w, x)
            if verify and k in (0, n // (2 * BLOCK) - 1):
                p2, y2 = independent(w, x)
                np.testing.assert_array_equal(pred, p2)
                np.testing.assert_array_equal(y, y2)
            good = pred == y
            scores[j, :, 0] += good.sum(1)
            scores[j, :, 1] += (good & good[:1]).sum(1)
            scores[j, :, 2] += (pred == pred[:1]).sum(1)
    return scores
