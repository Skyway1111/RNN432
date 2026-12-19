"""Exploratory after opening the six forecast horizons. No refitting on validation."""
from hashlib import sha256
from io import BytesIO
from subprocess import check_output
import sys
from time import process_time

import numpy as np

from forecast import STATE, load, ridge
from probe import CACHE, HERE, HASH, SOURCE, STEPS, TEST, PERFECT, Panel


def innovations():
    """Break terminal G prediction error into propagated single-transition residuals."""
    train, labels = load('develop')
    data = np.load(CACHE/'outcomes.npz')['obs']
    keys = [labels.index(k) for k in STATE]
    y = data[:,:,keys]
    x = train[:,:,keys]
    for z in (x,y):
        assert z[:,:,0].max()<PERFECT
        z[:,:,0] = np.sqrt(PERFECT-z[:,:,0])
    # Recover the *same* affine maps by evaluation at 0 and the six basis vectors.
    basis = np.vstack([np.zeros(6),np.eye(6)])
    A, b, residuals = [], [], []
    predicted = [y[:,0]]
    for t in range(6):
        fit = ridge(x[:,t],x[:,t+1],basis,4)
        A.append(fit[1:]-fit[0])
        b.append(fit[0])
        residuals.append(y[:,t+1]-(y[:,t]@A[t]+b[t]))
        predicted.append(predicted[-1]@A[t]+b[t])
    pred = np.stack(predicted,1)
    frozen = np.load(HERE/'sealed.npz')
    g = frozen['forecast'][frozen['names'].tolist().index('clock'),:,:,0]
    assert pred[:,:,0].min()>0
    np.testing.assert_allclose(PERFECT-pred[:,1:,0]**2,g,atol=1e-12)
    # With d=sqrt(perfect−G), Ghat−G=(d+dhat)(d−dhat).
    component = np.zeros((len(y),6,6))
    product = np.eye(6)
    for t in reversed(range(6)):
        component[:,t] = residuals[t]*product[:,0]*(y[:,-1,:1]+pred[:,-1,:1])
        product = A[t] @ product
    target = data[:,-1,0]
    err = g[:,-1]-target
    np.testing.assert_allclose(component.sum((1,2)),err,atol=1e-12)
    # Restart at age j with one group of measured coordinates or both. Diagnostic only.
    restart = []
    for j in range(1,6):
        group = []
        for which in ([], [0], [1,2,3,4,5], list(range(6))):
            z = pred[:,j].copy()
            z[:,which] = y[:,j][:,which]
            for t in range(j,6):
                z = z@A[t]+b[t]
            group.append(PERFECT-z[:,0].clip(0)**2-target)
        restart.append(group)
    result = dict(component=component,restart=np.array(restart).transpose(2,0,1))
    print('terminal additive error reconstruction',abs(component.sum((1,2))-err).max())
    return result


def intermediate(smoke=False):
    f = check_output(['git','show',SOURCE])
    assert sha256(f).hexdigest()==HASH
    ids = TEST[:2] if smoke else TEST
    with np.load(BytesIO(f)) as z:
        grid = z['steps']
        take = (grid>STEPS[0]) & ~np.isin(grid,STEPS)
        ages = grid[take]
        weights = z['earlier'][ids][:,take[:-1]].astype(float)
    out = []
    for k,ws in zip(ids,weights):
        panel = Panel(5110000+k)
        out.append([panel.measure(w,structure=False) for w in ws])
        if len(out)%24==0:
            print('intermediate',len(out),'CPU',round(process_time(),2))
    assert np.isfinite(out).all()
    print('intermediate grid',ages,'mean G',np.array(out).mean(0))
    return dict(interG=np.array(out),ages=ages)


if __name__=='__main__':
    smoke = sys.argv[1]=='smoke'
    diagnostic = innovations()
    more = intermediate(smoke)
    if not smoke:
        np.savez(CACHE/'diagnostic.npz',**diagnostic,**more)
