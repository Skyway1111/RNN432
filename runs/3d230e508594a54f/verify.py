"""Replay a decisive block in each arm, rederive the local laws, and check exact decisions."""
import numpy as np
import audit
import law
import pulse
import redraw
from common import *


def check_redraw(nreps):
    z = load('prefix')
    w = starts(1940000,1958000)
    sign = design(w)[0]
    ix = np.flatnonzero(sign[:,0]!=sign[:,1])
    np.testing.assert_array_equal(z['start'],w[ix])
    np.testing.assert_array_equal(z['seed'],ix+1940000)
    print('screen counts and hash',len(w),len(ix),np.bincount(z['group']+1),digest(z))
    for i,state in enumerate(z['state']):
        a = state[0,:2]
        k = np.argmax(abs(a))
        y = support(state[0])
        expected = -1 if y==2 else 3 if y==0 else 1 if abs(a[1-k])<=.06 else 2 if abs(a[1-k])>=.55 else 0
        assert z['group'][i]==expected and z['side'][i]==y and z['k'][i]==k and z['p'][i]==np.sign(a[k])
    meta = cohort(384)
    rows = [0,191,383]
    check_rows(meta,rows,lambda i:prefix((meta['seed'][i],meta['start'][i])))
    check_rows(load('polar'),rows,lambda i:law.predict(take(meta,i)))
    check_rows(load('noise'),rows,lambda i:law.simulate(take(meta,i),4096))
    print("frozen fourth moment convolution max error over 3 starts at 1,8,64",
          np.max([law.dynamic_check(take(meta,i)) for i in rows],axis=0))
    for rep in range(nreps):
        z = load(f'wedge{rep}')
        cases = [0,len(z['seed'])//2,len(z['seed'])-1]
        names = redraw.POLICIES[:4] if rep else redraw.MODES
        check_rows(z,cases,lambda i: redraw.trial(take(meta,i),names,rep))
        print('exact step-level timing dose max discrepancy',
              np.max(abs(z['dose'][:,0,:3]-z['dose'][:,5,:3])))
        assert np.array_equal(z['dose'][:,0,:3],z['dose'][:,5,:3])
        if not rep:
            check_rows(z,[1],lambda i:audit.audit_redraw(take(meta,i)))
            ends = z['snaps'][:,-1,:4]
            audit.check_choices(z,ends,supports(ends),74)
            full = z['snaps'][0,:,-1]
            row = take(meta,0)
            s = row['state'][None].copy()
            out = np.empty((BLOCK,1,10))
            release = np.zeros((1,2),np.int32)
            r = rng(row['seed'],1)
            for t in range(CUT,END,BLOCK):
                if t==WARM:
                    r = rng(row['seed'],4)
                tiny._kernel()(t,BLOCK,1,r.standard_normal((BLOCK,2,B)),s,out,release)
                sel = (redraw.TIMES>t)&(redraw.TIMES<=t+BLOCK)
                np.testing.assert_array_equal(full[sel],out[redraw.TIMES[sel]-t-1,0])
            print('unaltered redraw arm matches stock bitwise at all checkpoints')


def check_pulse():
    import experiment as ex
    f = load('forecast')
    n = len(f['seed'])
    p = ex.primary(n)
    for k,v in p.items():
        np.testing.assert_array_equal(f[k],v)
    idx = np.r_[0,np.flatnonzero(f['delta']!=0)[:2],n//2,n-1]
    import blind
    for k,v in blind.signs_hidden(take(p,idx)).items():
        np.testing.assert_array_equal(v,load('blind')[k][idx])
    ref = ex.forecast_set(take(p,idx))
    for k,v in ref.items():
        np.testing.assert_array_equal(v,f[k][idx])
    print('ordinary initialization, assignment signs, and per-start forecasts verified',n,idx)
    print('law exact enumeration mean, cov, third, joint discrepancy maxima',np.max([
        audit.pulse_law(p['start'][i],rng(p['seed'][i],41).standard_normal((2,B)),ex.SIZE)
        for i in idx],0))
    print('torch first both and m/v identity W,m,v',audit.torch_first(take(p,0),41,ex.SIZE))
    for name,stage,limit in [('pulse',41,WARM),('alternate',42,END)]:
        if not (HERE/f'{name}.npz').exists():
            continue
        z = load(name)
        size = len(z['seed'])
        check_rows(z,[0,size//2,size-1],lambda i:pulse.trial(take(f,i),ex.CORE,[ex.SIZE],limit,stage,dense=True))
        full = tiny.train(p['start'][0],[int(p['seed'][0]),stage],limit)
        np.testing.assert_array_equal(z['snaps'][0,:,-1],full[pulse.TIMES[pulse.TIMES<=limit],0])
        print('ordinary training exact',name)
        if name=='pulse':
            audit.torch_path(take(p,0),take(z,0),ex.SIZE)
            end = z['snaps'][:,-1,:4]
            audit.check_choices(z,end,z['grid'][:,-1],48)
    c = load('controls')
    j = np.searchsorted(f['seed'],c['seed'])
    z = take(f,j)
    moved = load('move')
    np.testing.assert_array_equal(moved['seed'],c['seed'])
    cases = [0,len(j)//2,len(j)-1]
    ref = ex.move_set(take(z,cases))
    np.testing.assert_array_equal(ref['move'],moved['move'][cases])
    for i in cases:
        trial,error = audit.check_erase(take(z,i),ex.MODES,ex.SCALES,41)
        for key,value in trial.items():
            if key!='grid':
                np.testing.assert_array_equal(c[key][i],value)
        print('control replay, subtraction error W,m,v',z['seed'][i],error)
    print('control forecast & trajectories verified')


if __name__=='__main__':
    import sys
    np.set_printoptions(precision=9)
    check_redraw(int(sys.argv[1]))
    check_pulse()
