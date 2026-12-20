"""Independent direct-count check using only archived arrays and split references."""
from pathlib import Path
import csv
import numpy as np

d=Path(__file__).resolve().parent
halves=np.load(d/'truth.npz')['hits']/(2**20)
lo,hi=np.moveaxis(halves,-1,0)
v=((lo+hi)/2-lo*hi).mean(0)
raw=np.load(d/'forecast.npz')
est=raw['est'][:,1]
parts=raw['stats'][:,1,...,0]
np.testing.assert_allclose(est[...,0],(parts[...,0]+5*parts[...,1])/6,atol=5e-16,rtol=0)
with np.load(d/'iid.npz') as z:
    y=(z['hits']/z['n']).reshape(len(lo),2,4,10).transpose(0,2,1,3)
    grant=z['n'][:,:2]
values=np.concatenate([est[...,:2],y[...,:2]],axis=-1)
errors=(values-lo[:,None,:,None])*(values-hi[:,None,:,None])
truth=(halves[...,0]+halves[...,1])/2-halves[...,0]*halves[...,1]
stack=np.column_stack([errors.reshape(len(lo),-1),truth])
def ratios(rows):
    loss=rows[:,:-2].reshape(-1,4,2,4)
    var=rows[:,None,-2:]
    h=loss[...,0]
    expected=h/var
    actual=h[...,None]/loss[...,2:]
    analytic=expected[...,None]*grant[:,None,:]
    return np.concatenate([analytic,actual],-1).mean((1,2))

r=ratios(stack.mean(0,keepdims=True))[0]
with open(d/'primary.tsv') as f:
    expected=[float(row['ratio']) for row in csv.DictReader(f,delimiter='\t')
              if row['phase']=='0' and row['fresh']=='1' and row['target']!='H/P']
np.testing.assert_allclose(r[:2],expected,rtol=0,atol=.003)
rng=np.random.default_rng(5469900)
cube=stack.reshape(6,128,-1)
def draw():
    a=rng.integers(0,128,(6,128,250))
    mean=sum(cube[i,a[i]].sum(0) for i in range(6))/768
    return ratios(mean)
boot=np.concatenate([draw() for _ in range(40)])
sd=boot.std(0,ddof=1)
critical=np.quantile(np.max(abs((boot-r)/sd),1),.95)
print("cross-half H relative to theoretical fresh, bank, actual fresh, bank")
print('recomputed joint 95% across 4 means',critical,np.column_stack([r,r-critical*sd,r+critical*sd]))
assert np.all(r-critical*sd>0)
for f in d.glob('*.tsv'):
    with f.open() as source:
        table=csv.reader(source,delimiter='\t')
        keys=next(table)
        assert len(set(keys))==len(keys)
        for row in table:
            assert len(row)==len(keys)
            assert not any('NpzFile' in x or x.lower()=='nan' for x in row)
print("TSV shape and field checks passed")
