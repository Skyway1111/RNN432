"""Open validation trajectories only after the prediction seal."""
from time import process_time

import numpy as np

from probe import CACHE, HERE, TEST, Panel, archive
from forecast import load


def evaluate():
    f = np.load(HERE/'sealed.npz')
    start, names = load('start')
    np.testing.assert_array_equal(f['start'],start[:,0])
    np.testing.assert_array_equal(f['labels'],names)
    weights = archive(TEST,np.arange(1,7))
    rows = []
    for i,ws in zip(TEST,weights):
        p = Panel(5110000+i)
        values = []
        for w in ws:
            row,_ = p.measure(w)
            assert names == list(row)
            values.append(list(row.values()))
        rows.append(values)
        if len(rows)%16==0:
            print('opening',len(rows),'starts CPU',round(process_time(),2))
    data = np.concatenate([start,np.array(rows)],1)
    assert np.isfinite(data).all()
    print('G mean',data[:,:,0].mean(0))
    np.savez(CACHE/'outcomes.npz', obs=data, names=names)


if __name__=='__main__':
    evaluate()
