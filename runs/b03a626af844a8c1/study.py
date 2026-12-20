"""Replays and controls. Call after acquiring the anchor or the complete panel."""
import sys
from time import monotonic
from base import BASE, digest, grouped, memory, np, setup, th, upstream
from mechanics import at_state, coefficients, grouped_grad, local, prefixes
from panel import CACHE, save
from variants import (crossed, independent, production_grad_stock_update,
                      reverse_panel, siblings)


def read(seeds):
    sg,p = {},{}
    for seed in seeds:
        with np.load(CACHE / f'main-{seed}.npz') as z:
            sg[seed] = dict(zip(z['t'],z['sg']))
            p[seed] = dict(zip(z['t'],z['p']))
    return sg,p


def repeat_local(data):
    """Re-run each diagnostic on its saved input without advancing across ages."""
    seeds = data['local_seeds']
    tr = grouped(seeds)
    by_age = data['local_raw'].reshape(len(data['ages']),len(seeds),-1,432)
    for k,(t,a) in enumerate(zip(data['ages'],by_age)):
        t = int(t)
        tr.start(a[:,:3],t)
        src = th.stack(tr.tensors(),1)
        tr.advance(1)
        dst = th.stack(tr.tensors(),1)
        gr,ms,ce = grouped_grad(src[:,0].contiguous(),tr.x,tr.target)
        assert th.equal(gr,tr.w.grad)
        for j,s in enumerate(seeds):
            keys,row,raw = at_state(int(s),t,src[j],dst[j],tr.x[j],tr.target[j],gr[j],ms[j],ce[j])
            assert np.array_equal(data['keys'],keys)
            assert np.array_equal(a[j],raw), (t,s)
            assert np.array_equal(data['local'][k,j],row),(t,s)
    print('exact independent local restart in group of eight',len(by_age)*len(seeds),
          'SHA256',digest(by_age))


def variants(seeds,sg,p,stop):
    f = production_grad_stock_update(seeds,stop)
    first = np.stack([sg[s][1][1] for s in seeds])
    assert np.array_equal(first,f[1])
    return dict(reverse=reverse_panel(seeds,sg,stop),siblings=siblings(seeds,sg,p,stop),
                explicit=independent(seeds,sg,stop),f=f[stop],c=crossed(seeds,sg,stop))


def main(job):
    tic = monotonic()
    setup()
    seeds = np.arange(5551000,5551016 if job in ('cohort','cross','inversion','release') else 5551001)
    sg,p = read(seeds)
    if job=='pilot':
        coefficients()
        prefixes(seeds,sg,64)
        data = local(sg,(0,1,63))
        repeat_local(data)
        variants(seeds,sg,p,128)
    elif job=='local':
        coefficients()
        data = local(sg)
        save(CACHE / 'local.npz',**data)
        repeat_local(data)
    elif job=='cohort':
        data = prefixes(seeds,sg)
        save(CACHE / 'prefix.npz',prefix=data)
        check = prefixes(seeds[:1],sg)
        assert np.array_equal(data[:1],check)
        print('exact paired mask prefix repeat',digest(check))
    elif job=='cross':
        data = variants(seeds,sg,p,BASE)
        save(CACHE / 'variants.npz',**data)
    elif job=='inversion':
        from inversion import through_warmup
        through_warmup(seeds,sg)
    elif job=='release':
        locked = []
        data = prefixes(seeds,sg,snapshots=locked)
        with np.load(CACHE/'prefix.npz') as a:
            assert np.array_equal(data,a['prefix'])
        base = np.stack([sg[i][256] for i in seeds],axis=1)
        g = grouped(np.tile(seeds,3))
        initial = np.concatenate([*base,np.stack(locked)])
        g.start(initial,t=256)
        ages = np.array([256,512,1024,2048,4096,8192,BASE])
        states = []
        for t in ages:
            g.advance(int(t)-g.age)
            state = (initial if t==256 else g.state()).reshape(3,len(seeds),3,432)
            assert np.array_equal(state[1],np.stack([sg[i][t][1] for i in seeds]))
            states.append(state[:,:,0])
        save(CACHE/'release.npz',release_ages=ages,release=np.stack(states))
        print('exact full mask prefix replay, SHA256',digest(data),'common continuation',digest(states))
    elif job=='official':
        import os
        raw = upstream(int(seeds[0]),BASE)
        same = np.array_equal(raw,sg[seeds[0]][BASE][0,0])
        print('official train W warmup rerun',os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
              same,digest(raw),'max err',np.max(np.abs(raw-sg[seeds[0]][BASE][0,0])))
        assert same
    else:
        raise ValueError(job)
    memory()
    print('elapsed',round(monotonic()-tic,3))


if __name__ == '__main__':
    main(sys.argv[1])
