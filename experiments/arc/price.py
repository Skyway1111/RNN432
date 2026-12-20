"""Invert monotone time curves for calls through the public Python interfaces."""

import sys
from pathlib import Path

import numpy as np


def quotes(path):
    with np.load(path) as a:
        m = np.median(a["values"], axis=0)
        times = np.median(m, axis=0)
        curve = np.maximum.accumulate(np.median(a["curves"], axis=0), axis=0)
        for b, cap in enumerate(a["levels"]):
            for j, name in enumerate(a["contenders"]):
                if not np.isfinite(times[b, j, 0]):
                    continue
                for c, clock in enumerate(("wall", "thread")):
                    t = times[b, j, c]
                    for k, reference in enumerate(a["baseline"]):
                        ns = curve[:, k, c]
                        if ns[0] > t or t > ns[-1]:
                            raise ValueError(f"unbracketed {cap} {name} {clock} {reference}")
                        n = np.interp(t, ns, a["sizes"])
                        low, high = np.quantile(m[:, b, j, c], [0.1, 0.9])
                        yield (
                            int(a["core"]),
                            clock,
                            name,
                            int(cap),
                            reference,
                            t / 1000,
                            low / 1000,
                            high / 1000,
                            int(16 * np.ceil(n / 16)),
                            n * 2880 / cap,
                        )


if __name__ == "__main__":
    print("core clock method cap sampler us p10 p90 n relative".replace(" ", "\t"))
    for path in sys.argv[1:]:
        for row in quotes(Path(path)):
            print(*row, sep="\t")
