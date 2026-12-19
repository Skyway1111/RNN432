"""Post-lock diagnostics for one bad learner and the rare least-stable line."""

import numpy as np
import area, center
from cohorts import LEVELS, read, weights, save
from reference import panels
from verify import scalar


def fragile():
    t, _ = center.layout(8)
    w = weights(0)[:, :, :2]
    keep = []
    for b in range(0, len(w), 12):
        v = np.ascontiguousarray(w[b : b + 12])
        fine = area.solve(v, t, 32000000, 4, True, "wide")[1][..., :3]
        fast = center.compute(v, t, detail=True)[1][..., :3]
        size = abs((fine - fast).sum(-1))
        for s in range(2):
            r, j, u = np.unravel_index(np.argmax(size[:, s]), size[:, s].shape)
            keep.append(
                (size[r, s, j, u], b + r, s, j, u, fine[r, s, j, u], fast[r, s, j, u])
            )
    for s in range(2):
        e, b, _, j, u, f, g = max((a for a in keep if a[2] == s), key=lambda a: a[0])
        exact = scalar(w[b, s, j], t[u])
        approx = w[b, s, j].astype("f").astype(float)
        rounding = scalar(approx, t[u])
        rounded = t[u].copy()
        rounded[:10] = rounded[:10].astype("f")
        f32 = scalar(approx, rounded)
        print(
            "largest conditional difference",
            e,
            "model",
            2160000 + b,
            "scale",
            s,
            "j",
            j,
            "row",
            u,
            "positions",
            t[u, 10:13],
            "net error contribution",
            e * t[u, -1] / t[:, -1].sum(),
            "\nwide",
            f,
            "live",
            g,
            "numpy",
            exact,
            "rounded W",
            rounding,
            "rounded W and X",
            f32,
        )
        assert max(abs(exact - f)) < 1e-7


def outlier():
    # Largest observed primary relative error at .9M. Diagnostic only.
    ref = read("truth0")["halves"][:, 0].sum(-1) / 2**21
    guesses = read("f0_1")["pred"][:, 0, :, 0]
    relative = ((guesses - ref) ** 2).mean(-1) / np.mean(ref * (1 - ref), -1)
    b = int(np.argmax(relative))
    print(
        "post hoc selected worst learner",
        2160000 + b,
        "bias",
        (guesses[b] - ref[b]).mean(),
    )
    w = weights(0, b, b + 1)[0, 0]
    rng = np.random.default_rng([2437700, b])
    x = rng.standard_normal((10, 2**18))
    # The fourth rank and lower slots are not needed to label the three strata.
    by = np.zeros((3, 10))
    kref = np.zeros(10)
    for net in w:
        ok, d = panels(net, x)
        order = np.stack([d[2] // 100, (d[2] // 10) % 10, d[2] % 10], -1)
        k = order.max(1)
        role = 2 - np.argmax(order, axis=1)
        np.add.at(by, (role, d[1]), ~ok)
        np.add.at(kref, k, ~ok)
    by /= len(w) * x.shape[1]
    kref /= len(w) * x.shape[1]
    print("direct auxiliary mean error", by.sum(), "reference", 1 - ref[b].mean())
    records = []
    for n in LEVELS:
        t, _ = center.layout(n)
        y, d, _ = center.compute(w, t, 900000 * n, True)
        if np.min(y[:, 2]) < len(t):
            print("incomplete rows, skip decomposition", n)
            continue
        import balance

        _, _, size, _, labels, _ = balance.roles(t)
        miss = (size - d[:, :, :3].mean(0)) * t[:, 18:21] / t[:, -1].sum()
        q = np.zeros((3, 10))
        np.add.at(q, (np.arange(3)[None, :], labels), miss)
        terminal = np.bincount(t[:, 12].astype(int), weights=miss.sum(-1))
        np.testing.assert_allclose(q.sum(), 1 - y[:, 0].mean(), atol=1e-12)
        records.append(q)
        print(
            "n",
            n,
            "direct minus predicted miss mass per band",
            np.round((by - q).sum(1), 5),
            "per target",
            np.round((by - q).sum(0), 5),
            "per k",
            np.round(kref - terminal, 5),
        )
    save("exceptions", by=by, estimate=np.array(records))


if __name__ == "__main__":
    fragile()
    outlier()
