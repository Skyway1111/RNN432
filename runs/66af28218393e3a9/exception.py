"""Stock-autograd replay of influential length-ten starts after the primary test."""
import os

import numpy as np

from decide import ARMS, recount
from learn import setup, train
from task import TMP


def main():
    setup()
    os.environ['STOCK'] = '1'
    # Largest positive LF numerator, largest hard contrast, largest negative LF numerator.
    for seed in (1670010,1670012,1670022):
        with np.load(TMP/f'train-{seed}-16-10.npz') as saved:
            out = train(16,10,seed,ARMS)
            for k in out:
                np.testing.assert_array_equal(out[k],saved[k])
        codes = np.load(TMP/f'decide-{seed}-16-10.npy')
        assert not recount(16,10,seed,codes)
        w = dict(zip(ARMS,out['snap'][-1,0].astype(float)))
        h = w['Z']-w['N']
        lf = (w['L']-w['F'])@h
        ji = (w['J']-w['I'])@h
        print('d16 n10 verified',seed,'LF JI numerators and denominator',lf,ji,h@h,
              'decision and tie checks',codes.size,flush=True)


if __name__=='__main__':
    main()
