"""Check scoring functions on development cases only."""
import numpy as np

from archive import compact
from base import DEV
from results import Data, primary, extra_tests

if __name__ == "__main__":
    rows = [compact(i) for i in (DEV,DEV+1)]
    data = {key:np.stack([row[key] for row in rows]) for key in rows[0]}
    dev = Data(dict(seed=np.array([DEV, DEV+1]), **data))
    print("Development, two starts only. No held-out data.")
    primary(dev)
    extra_tests(dev)
