"""Run the report path on earlier weights only; simulated release layout is not evidence."""
from tempfile import TemporaryDirectory
import contextlib
import io

from common import *
from pack import MOBILE
from freeze import deploy
from near import opportunity,TRIAL
from report import Study,analyse
from score import measure,trajectories,make,PAIRS,EXTRA,ARMS,AFTER


def dry(out):
    with np.load(HERE/'calibration.npz') as z:
        feats = dict(z)
    with np.load(CACHE/'archive_813000.npz') as z:
        old = dict(z)
    sites = feats['sites']
    state = feats['state']
    rows = [opportunity(v,k,*TRIAL) for v,k in zip(state,sites)]
    aux,early = map(np.stack,zip(*rows))
    pre = {k:feats[k] for k in ['sites','edge','x','direct']}
    pred = dict(**pre,**deploy(pre,feats),opportunity=aux,immediate=early)
    ps = [make(PILOT+27,128,2048)]
    np.savez(out/'pred.npz',**pred)
    # Use all 64 for a real 12/52 matched archive split.
    active = old['w']
    late = active[:,[ARMS.index(k) for k in AFTER+'D'],-5:]
    for stage,w,arms,tests in [('prefix',state[:,None,:1],'N',()),('active',active,ARMS,PAIRS),('release',late,AFTER+'X',EXTRA)]:
        obs = measure(w[:,:,-1],sites,ps,arms,tests)
        obs['w'] = w[:,:,-1]
        z = trajectories(w,sites)
        narrow = [list(obs['names']).index(k) for k in MOBILE]
        obs['values'] = z['values']
        obs['growth'] = z['growth'][...,narrow]
        obs['again'] = obs['growth'][:,:1]
        obs['repeat32'] = active[:,0,-1]
        obs['log'] = old['log']
        np.savez(out/(stage+'.npz'),**obs)
    ready = Study(out,True,200)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analyse(ready,True)
        from challenge import paired,independent
        from formation import timing,signs,credit
        credit(ready)
        from overlap import overlap,within
        paired(ready,ready.current,True)
        independent(ready)
        timing(ready)
        signs(ready)
        overlap(ready,.35)
        within(ready)
    print('Archive layout smoke only, 200 resamples, simulated release; rows',len(buf.getvalue().splitlines()))


if __name__=='__main__':
    with TemporaryDirectory(dir=CACHE) as d:
        dry(Path(d))
