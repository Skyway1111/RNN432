"""Cross redrawn futures with independent evaluation panels at the same release state."""
from concurrent.futures import ThreadPoolExecutor
import sys
from time import process_time

import numpy as np
import experiment as job
from common import HOME, load, store, stream
from hardscore import scores

FUTURES = (6,11,13,15)
PANELS = (7,12,14,16)
T = 32768

def crossed(i, s, size):
    draws = []
    for j in FUTURES[:size]:
        one, _, g, _, _ = job.response(s, T, job.draw(i,T,j,2,1024))
        draws.append(job.intervene(one,g,T,False)[:,:,0])
    w = np.stack(draws).reshape(-1,432)
    raw = []
    for j in PANELS[:size]:
        x = stream(i,T,j).standard_normal((job.TEST_ROWS,9))
        v = scores(w,x)[0][:,:3]
        raw.append(v.reshape(size,5,2,3))
    return np.stack(raw,axis=1)

def acquire(size,count):
    assert 2 <= size <= len(FUTURES)
    p = load(HOME/'prior_main.npz')
    d = load(HOME/'live_main.npz')
    np.testing.assert_array_equal(p['ids'],d['ids'])
    def run(i):
        z = crossed(i, job.release(job.row(p,i)),size)
        np.testing.assert_array_equal(z[0,0], d['level'][i,job.DOSES,:,:3])
        return z
    tic = process_time()
    out = []
    with ThreadPoolExecutor(2) as pool:
        for i,v in enumerate(pool.map(run,range(count)),1):
            out.append(v)
            if i==1 or i%16==0:
                print('crossed futures x panels',size,i,'CPU',round(process_time()-tic,2))
    path = HOME/'cross.npz'
    if count == len(p['ids']):
        store(path,ids=p['ids'],futures=FUTURES[:size],panels=PANELS[:size],level=np.stack(out))
    elif path.exists():
        ref=load(path)
        np.testing.assert_array_equal(np.stack(out),ref['level'][:count,:size,:size])
        print('exact crossed subset',count)

if __name__=='__main__':
    acquire(*map(int,sys.argv[1:]))
