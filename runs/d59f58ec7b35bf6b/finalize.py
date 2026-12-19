"""Score completed iid blocks and verify the exceptional edited solutions."""
from fractions import Fraction
import numpy as np

from cube import CACHE, X, Y, logits
from exact import certify
from panels import normal
from summary import metrics, report, table, verdict

root=CACHE/'held'
y=np.random.default_rng(1996110).standard_normal((4096,3))
indices=np.argsort(abs(y),axis=1)
positive=y.prod(1)>0
for name in 'PQN':
    answer=np.argsort(y,axis=1)[:,1] if name=='N' else indices[np.arange(len(y)),(positive==(name=='P')).astype(int)]
    rows={}
    for age in (4096,8192,16384,32768,65536):
        w=normal(root,name,age)
        assert len(w)==96
        rows[age]=metrics(w,name)
        rows[age]['iid']=(logits(w,y).argmax(-1)==answer).mean(1)
    table('Gaussian '+name,rows,['iid','acc','S','low','high','T'])
    report('Gaussian-16384-'+name,{k:rows[16384][k] for k in ('S','acc','iid')},
           {'S':('<',.02)} if name=='P' else {},1997025)
seeds=np.load(root/'freeze.npz')
j=np.flatnonzero(seeds['seeds'][seeds['B']]==1983735)[0]
for name in ('PR1','PX1'):
    w=np.load(root/'steer.npz')[name+'_8192'][j]
    margin=certify(w,1,0,(Fraction(2,3),Fraction(5,9),Fraction(8,9)))
    print('1983735',name,'exact fixed margin',margin,float(margin),'weights',w.tolist())
verdict()
