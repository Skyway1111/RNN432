"""Join disjoint chunks. All proof offsets are learner boundaries."""
import sys
import numpy as np
from run import save
from data import CACHE, HERE


def join(mode):
    a = []
    for j in range(0,304,76):
        with np.load(CACHE/f'{mode}{j}.npz') as z:
            a.append(dict(z))
    result = {}
    for key in a[0]:
        series = [v[key] for v in a]
        if key in ('n','cap','specs'):
            assert all(np.array_equal(p,series[0]) for p in series)
            result[key] = series[0]
        elif key == 'cuts':
            result[key] = np.r_[0,np.cumsum(np.concatenate([np.diff(p) for p in series]))]
        else:
            result[key] = np.concatenate(series)
    assert result['cuts'][-1] == len(result['proofs'])
    np.testing.assert_array_equal(result['seeds'],np.r_[2160016:2160192,2322000:2322128])
    save(HERE/(mode+'.npz'),**result)


if __name__ == '__main__':
    join(sys.argv[1])
