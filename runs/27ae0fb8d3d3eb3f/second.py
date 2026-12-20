"""Train and challenge the last-label versus earlier-class feedback hypothesis."""
import sys
from time import monotonic
from panel import panel,design
from spec import *

METHODS = ('F','Z','I','J','X','K','B','O','b','o','i','x','h','r','Q')
EDITS = ('D','T','M')
LABELS = ('N',)+tuple(m+a for m in METHODS for a in EDITS)
TIMES = (0,1,2,4,8,16,32,128,512)

def keys(j,i,k):
    return [START+6600+j*GROUP+i,k]

def fit_one(w,direction,exits):
    d = design(w,direction,exits)
    e = design(w,direction,exits,True)
    result = {}
    for name in ('p','q','delta'):
        result[name] = np.stack([(e if a[0]=='Q' else d)[name][ARMS.index(a[-1])] for a in LABELS])
    for name in ('fit','stats'):
        result[name] = np.stack([r[name] for r in (d,e)])
    return result

def join(rows):
    return {key:np.stack([r[key] for r in rows]) for key in rows[0]}

def fit(age,group):
    tic = monotonic()
    w = read(file('fresh',group,age))['s'][:,0].astype(float)
    rows = [fit_one(v,panel(keys(group,i,0),NCAL,NCAL),panel(keys(group,i,1),NDOSE))
             for i,v in enumerate(w)]
    store(file('newfit',group,age),**join(rows))
    print('feedback fit',age,group,'elapsed',monotonic()-tic)

if __name__=='__main__':
    for age in map(int,sys.argv[1:]):
        for group in range(COUNT//GROUP):
            fit(age,group)
