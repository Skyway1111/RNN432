"""Independent FP64 direct class decisions for #2385."""
from redirect import METHODS,FIELDS
from recount import count,run
from panel import panel
from spec import *
from time import monotonic
import sys

def check(j,n):
    scores = read(file('redirect',j))
    weights = read(file('last',j))['w'][:,1].astype(float)
    tic = monotonic()
    total = ties = correct = 0
    for i in range(n):
        for panel_id,stream in enumerate((2,4)):
            q,y,x = panel([START+700+j*GROUP+i,stream],NQ,NI)
            np.testing.assert_array_equal(q.argsort(-1)[:,:,-2],y)
            labels = np.argpartition(x,-2,axis=-1)[:,-2]
            for label in ('stale','J','cell','rival','weight','bias','ridge'):
                k = METHODS.index(label)
                w = np.concatenate((weights[i,:272],scores['w'][i,k]))
                value,m = count(w,q,y)
                assert value==scores['test'][i,panel_id,k,FIELDS.index('Y')]
                total += 1
                ties += m
                if label in ('ridge','stale'):
                    p = run(x,w).argmax(1)
                    assert (p==labels).mean()==scores['test'][i,panel_id,k,FIELDS.index('acc')]
                    correct += 1
    print('CPU redirect group',j,'Y counts, ties, iid counts',total,ties,correct,'s',monotonic()-tic)

if __name__=='__main__':
    n = int(sys.argv[1])
    for j in range(COUNT//GROUP if n==GROUP else 1):
        check(j,n)
