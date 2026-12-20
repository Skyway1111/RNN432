"""Read only the release designs and independent simulated outcomes."""
from hashlib import sha256
from metrics import curve, h, sample, emulators, crossings
from common import HOME, load
import numpy as np

for name in ('starts','prior_main','prior_earlier'):
    path = HOME/f'{name}.npz'
    print(path.name,sha256(path.read_bytes()).hexdigest())
    if name == 'starts':
        continue
    d = load(path)
    print('First/last learner',d['ids'][[0,-1]],'age',d['age'],'dose',d['dose'])
    print('release max step length, edit distance, slope, pairwise CE gaps',d['resid'].max(0))
    print('release angle mean/min cosine',d['align'].mean(),d['align'].min())
    for k,key in enumerate(('G','A')):
        print(key,'release and first',sample(d,'release',k).mean(),sample(d,'first',k).mean())
        for label,f in emulators(d,k).items():
            print(key,label,'dose means',np.round(f.mean(0),8),'pooled h',round(h(f.mean(0)),7),
                  'mean h',round(h(f).mean(),7),'all+,none,down,up,multiple',[int(c.sum()) for c in crossings(f)])
