"""Recover decisions for the registered equal 512-step follow-up from saved onset states."""
import sys

import numpy as np

from geometry import changes,regions,summary
from model import ROOT,WORK,parallel,pulse,rng
from stats import cond
from study import load
from trial import arm_record


def compare(job):
    seed,p,info,stage,onsets,first_time,first,ref=job
    t,late,h=map(int,info[:3])
    delays=(h,0) if late else (0,h)
    times=(*delays,first_time,first_time)
    xy=rng(seed,stage).standard_normal((max(times)+512,2,1024))
    full=[]
    for j,(s,wait) in enumerate(zip([*onsets,first,first],times)):
        path=pulse(s,t+wait,xy[wait:wait+512],info[3] if j!=3 else 0.)[0]
        np.testing.assert_array_equal(arm_record(path,p),ref[j])
        full.append(regions(path[-1,0],p))
    return [summary(r) for r in full],changes(full[2],full[0])


def report(root):
    s=load(root/'screen.npz')
    v=load(root/'trial.npz')
    mask=v['Fvalid']
    jobs=[]
    for i,k in enumerate(np.flatnonzero(s['take'])):
        for arm in (0,1):
            if mask[i,arm]:
                jobs.append((int(s['seed'][k]),int(s['p'][k]),s['info'][k],arm+1,
                             v['onsets'][i,arm],int(v['ne'][i,arm,0,0]),
                             v['snapshots'][i,arm,1],v['te'][i,arm,:4]))
    print('\nP3 exact decision replay on F eligible, 512 post-intervention updates for each arm')
    if not jobs:
        print('None eligible')
        return
    arms,changeset=zip(*parallel(compare,jobs))
    x=np.zeros((*mask.shape,4,9))
    z=np.zeros((*mask.shape,9))
    x[mask]=arms
    z[mask]=changeset
    print('Exact arm_record matches',len(jobs)*4,'through eligible follow-up')
    print('Y, acc0, acc1, strictOK, tie, strictErr, correct0/1')
    for j,name in enumerate(('R','O','F','Fmask')):
        print(name,x[mask][:,j,:-1].mean(0))
    for j,name in enumerate(('Y','acc0','acc1','strictOK','tie')):
        cond('Eligible R−F own+512 '+name,x[:,:,0,j]-x[:,:,2,j],mask)
    for j,name in enumerate(('strict flip','resolved','created','changed0','fixed0','damage0',
                             'changed1','fixed1','damage1')):
        cond('Eligible F→R own+512 '+name,z[:,:,j],mask)
    np.testing.assert_allclose(z[:,:,[4,7]]-z[:,:,[5,8]],x[:,:,0,1:3]-x[:,:,2,1:3],atol=2e-14)


if __name__=='__main__':
    report(WORK if '--pilot' in sys.argv else ROOT)
