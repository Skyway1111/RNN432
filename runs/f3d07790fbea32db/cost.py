"""Time deployed prediction, including features and argmax. Exclude input and file I/O."""
from time import process_time
import numpy as np
from data import END, normal, weights, choices
from fit import read
from learn import scores


def compare():
    x = normal(1771500,32768)
    w = weights('example')
    ms = ('P','T','W','S','Wide','U')
    saved = {m:read('main','example',END,m) for m in ms}

    def apply(m,v):
        if m=='net':
            return choices(w,v)
        return scores(v,m,*saved[m]).argmax(1)

    print('FP64 inference example PCG64 1771500 32768 rows, 5 alternating passes. Single core, Python/NumPy.')
    methods = ('net', *ms)
    guard = {m:apply(m,x[:128]) for m in methods}
    times = {m:[] for m in methods}
    for i in range(5):
        for m in methods[::(-1)**i]:
            start = process_time()
            y = apply(m,x)
            times[m].append(1.e6*(process_time()-start)/len(x))
            np.testing.assert_array_equal(y[:128],guard[m])
    for m in methods:
        print('inference',m,'CPU us/row median',round(np.median(times[m]),4),'all',
              *(f'{v:.4f}' for v in times[m]))


if __name__=='__main__':
    compare()
