"""Chunked selection, forecast freeze, warmup and independent suffix runs."""
import argparse

from experiment import *


def blocks(root, name):
    return sorted(root.glob(f'{name}-*.npz'))


def merge(paths):
    rows = [dict(np.load(p)) for p in paths]
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def save(path, z, tick=None):
    np.savez(path,**z)
    print(path.name,len(z['seed']),digest(*z.values()),'' if tick is None else
          f'CPU {time.process_time()-tick:.2f}',flush=True)


def starts(root):
    path = root/'initial.npz'
    if path.exists():
        return dict(np.load(path))
    tick = time.process_time()
    flag = []
    for left in range(1410000,1442768,512):
        seed = np.arange(left,left+512)
        w = np.stack([tiny.initial(int(s)) for s in seed])
        y, _ = design(w)
        ix = y[:,0]!=y[:,1]
        flag += [(s,u,m) for s,u,m in zip(seed[ix],w[ix],y[ix])]
    seed,w,y = map(np.stack,zip(*flag))
    z = dict(seed=seed,start=w,weak=y)
    save(path,z,tick)
    return z


def screen(root, limit):
    z = starts(root)
    tiny._kernel()
    def task(i):
        return prefix(z['seed'][i],z['start'][i])
    counts = np.zeros(4,int)
    with ThreadPoolExecutor(2) as pool:
        for i in range(0,min(len(z['seed']),limit),64):
            path = root/f'prefix-{i:04}.npz'
            if not path.exists():
                tick = time.process_time()
                chunk = stack(list(pool.map(task,range(i,min(i+64,len(z['seed']))))))
                save(path,chunk,tick)
            else:
                chunk = dict(np.load(path))
            groups = chunk['group']
            counts += [(groups==j).sum() for j in range(4)]
            print('prefix counts',counts,flush=True)
            if (counts >= [384,96,96,96]).all():
                return


def panel(root):
    data = merge(blocks(root,'prefix'))
    seeds = starts(root)['seed']
    assert np.array_equal(data['seed'],seeds[:len(data['seed'])])
    chosen = []
    for i,n in enumerate([384,96,96,96]):
        chosen.append(np.flatnonzero(data['group']==i)[:n])
        assert len(chosen[i])==n
    chosen.append(chosen[0][:96])
    rows = []
    for a,indices in enumerate(chosen):
        for i in indices:
            row = sample(data,i,a==4)
            assert a==4 or row['group']==a
            row['stratum'] = a
            rows.append(row)
    z = stack(rows)
    print('prefix range',data['seed'][[0,-1]],'counts (tie,sens,lo,hi,bi)',np.bincount(data['group']+1))
    for i,name in enumerate(LABELS):
        b = z['stratum']==i
        print(name, b.sum(),'expect both by Z,3A,D+r,A,r,D',(z['labels'][b]==0).sum(0),
              'near', (abs(z['Z'][b])<=.30).sum(),'median predicted W L,R,H',np.median(z['time'][b],0))
    save(root/'panel.npz',z)
    return z


def suffix(root, name='main', limit=9999, modes=FULL):
    build()
    z = dict(np.load(root/'panel.npz'))
    def task(i):
        meta = elements(z,i)
        return dict(seed=meta['seed'],**run_trial(meta,modes,alt=name=='alt'))
    with ThreadPoolExecutor(2) as pool:
        for start in range(0,min(len(z['seed']),limit),16):
            path = root/f'{name}-{start:04}.npz'
            if path.exists():
                continue
            tick = time.process_time()
            save(path,stack(list(pool.map(task,range(start,start+16)))),tick)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['screen','panel','main','alt'])
    parser.add_argument('root',type=Path)
    parser.add_argument('--limit',type=int,default=9999)
    parser.add_argument('--modes',nargs='+',default=ARMS)
    args = parser.parse_args()
    if args.stage=='screen':
        screen(args.root,args.limit)
    elif args.stage=='panel':
        panel(args.root)
    else:
        suffix(args.root,args.stage,args.limit,[ARMS.index(m) for m in args.modes])
