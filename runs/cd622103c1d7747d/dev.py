"""Separate development panels. No data paths from this file enter the estimator."""
import sys
import time
import numpy as np
from common import CACHE, CAPS, STREAM, classify, draw, load, old, panel, save, scalar


def trial(n, count):
    w = panel(2340000)
    x = STREAM(2340001).standard_normal((10,8192))
    t = time.process_time()
    hits = np.zeros((2,count,2), np.int64)
    for i in range(count):
        if i == 0:
            for a in w[:, i]:
                np.testing.assert_array_equal(classify(a, x), scalar(a, x))
        for j in range(2):
            for h in range(2):
                hits[j,i,h] = draw(w[j,i], n//2, [2340002,i,j,h])
        if (i+1) % 16 == 0 or i+1 == count:
            print(i+1, round(time.process_time()-t,3), hits[:,:i+1].mean((1,2))/(n//2), flush=True)
    save(CACHE/f'dev{count}.npz', n=n, hits=hits)
    if count > 4:
        y = np.array([old(w[:,:count], cap)[0] for cap in CAPS])
        r = hits.mean(2)/(n//2)
        print('parent MSE and mean error by cap')
        mse = (np.square(y-r)-r*(1-r)/(n-1)).mean(2)
        print(mse*(CAPS//2880)[:,None]/(r*(1-r)).mean(1))
        print((y-r).mean(2))


if __name__ == '__main__':
    trial(1 << int(sys.argv[1]), int(sys.argv[2]))
