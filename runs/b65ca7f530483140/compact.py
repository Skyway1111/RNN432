"""usage: compact.py DIR OUT   Keep what the scores read: accuracies, choices of pairs and donors, and weights at three ages. Moments regrow from seeds."""
import sys
from pathlib import Path

import numpy as np

for p in sorted(Path(sys.argv[1]).glob("*-58100*.npz")):
    z = np.load(p)
    np.savez_compressed(Path(sys.argv[2]) / p.name, **{k: z[k][:, :1] if k in ("s4096", "s6144", "s8192") else z[k] for k in z.files if k != "w16384"})
