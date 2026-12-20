"""Forecast and lock every sample before the first held native score."""
import sys
from time import process_time
from hashlib import sha256
import numpy as np
from design import D, TMP, AGES, N, digest, inputs, forecast

NAMES = ('prediction','risk','early','flag','ids','target')


def path(j,age,panel):
    return TMP/f'f{j}_{age}_{panel}.npz'


def read(j,age,panel):
    with np.load(path(j,age,panel)) as z:
        return tuple(z[k] for k in NAMES)


def indices(jobs):
    for j,age in jobs:
        for panel in range(2):
            yield int(j),int(age),panel


def stage(j,age,w,expected=None):
    t = process_time()
    for p in range(2):
        z = forecast(w,j,inputs(j,age,p))
        h = digest(z)
        if expected is not None:
            assert h==expected[j,age,p],(j,age,p,h,expected[j,age,p])
        np.savez(path(j,age,p),**dict(zip(NAMES,z,strict=True)))
    print('forecast',j,age,round(process_time()-t,4),h[:16])


def seal(n,k):
    jobs = np.array([(j,a) for a in AGES for j in range(k if a==AGES[2] else n)])
    weights = np.array([np.load(TMP/f'w{j}.npy')[AGES.index(a)] for j,a in jobs])
    assert weights.shape==(2*n+k,432) and weights.dtype==np.float32
    np.savez(D/'weights.npz',jobs=jobs,weights=weights)
    print('weights',digest((jobs,weights)))
    entries=[]
    primary=[]
    for j,a,p in indices(jobs):
        f = read(j,a,p)
        entries.append(f'{j} {a} {p} {digest(f)}\n')
        if a==65536:
            # Retain exact blind predicted class per intervention + the h8-only decoder.
            primary.append(np.vstack((f[0][:,:,0],f[2][:,2])))
    text = ''.join(entries)
    (D/'lock.txt').write_text(text)
    pred = np.stack(primary).reshape(n,2,7,N)
    np.savez_compressed(D/'primary.npz',prediction=pred)
    print('forecast_manifest',sha256(text.encode()).hexdigest(),'rows',len(entries)*N)
    print('archived_predictions',digest((pred,)),pred.shape)


def locked():
    with np.load(D/'weights.npz') as w:
        jobs,weights = w['jobs'], w['weights'].astype(float)
    manifest = {}
    for row in (D/'lock.txt').read_text().splitlines():
        j,a,p,h = row.split()
        manifest[int(j),int(a),int(p)] = h
    assert set(indices(jobs))==set(manifest)
    return jobs,weights,manifest


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='stage':
        first,stop,*ages=map(int,sys.argv[2:])
        for j in range(first,stop):
            for age in ages:
                stage(j,age,np.load(TMP/f'w{j}.npy')[AGES.index(age)].astype(float))
    elif mode=='seal':
        seal(*map(int,sys.argv[2:]))
    else:
        assert mode in ('quick','replay')
        jobs,w,expected=locked()
        for (j,age),v in zip(jobs,w):
            if mode=='quick' and not (j==0 and age==65536): continue
            stage(j,age,v,expected)
