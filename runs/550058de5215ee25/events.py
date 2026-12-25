"""usage: events.py LIVES OUT   Find releases: a unit on for 95% of inputs over 1,024 updates, then below 95%, and below 90% in most of the next 2,048 updates."""
import re
import sys
from pathlib import Path

import numpy as np

from filmscore import look


def releases(W):
    on, ev = look(W)[2][:, -1], []
    for k in range(16):
        for t in range(12, len(on) - 8):
            if (on[t - 4 : t, k] >= 0.95).all() and on[t, k] < 0.95 and (on[t + 1 : t + 9, k] < 0.9).mean() > 0.7:
                ev.append((256 * t, k))
                break
    return [e for e in ev if e[0] <= 12288]


if __name__ == "__main__":
    P = sorted(Path(sys.argv[1]).glob("life-*.npz"))
    ev = np.array([(int(re.findall(r"life-(\d+)", p.name)[0]), *e) for p in P for e in releases(np.load(p)["W"])])
    np.save(sys.argv[2], ev)
    print(len(P), "lives,", len(ev), "releases")
