"""Read-only grading of paired and forecast archives."""
import sys
from time import monotonic
from score import *


def raw(d,i,kind,j):
    return data(CACHE/f'{tag(d)}_{i}_{kind}_{j}.npz')


def group(d,i,j):
    tic = monotonic()
    where = 'cuda'
    t.cuda.set_per_process_memory_fraction(.22)
    cut,live,pred = (raw(d,i,k,j) for k in ('cut','live','pred'))
    w,p = live['w'],pred['w']
    assert w.shape==(GROUP,len(GRID),len(ARMS),sum(dimensions(d)))
    np.testing.assert_array_equal(w[:,:3,[0,-1]],p[:,:,[0,-1]])
    np.testing.assert_array_equal(live['x'][:,:3],pred['x'])
    summaries,conditional,cuts = [],[],[]
    for k,stream in enumerate(combine(w,d)):
        panel = panels(d,i+k,device=where)
        cuts.append(measure(cut['state'][k,:1],d,panel,None,where)[0][0])
        rows,fore = [],[]
        for u,s in enumerate(stream):
            row,z = measure(s,d,panel,SCORED.index('D'),where)
            rows.append(row)
            if u<3:
                fore.append(assess(p[k,u],z,s[SCORED.index('J')],d,panel,where))
        summaries.append(t.stack(rows))
        conditional.append(t.stack(fore))
    obs = t.stack(summaries).cpu().numpy()
    pr = t.stack(conditional).cpu().numpy()
    assert obs.shape[-1]==len(METRICS) and pr.shape[-1]==len(PMETRICS)
    np.testing.assert_allclose(obs[...,4]-obs[:,:,:1,4],obs[...,7]-obs[...,8],atol=1e-12)
    np.testing.assert_allclose(obs[...,6],obs[...,7]+obs[...,8]+obs[...,9],atol=1e-12)
    np.testing.assert_array_equal(obs[:,:3,SCORED.index('J'),9]*IID,pr[:,:,0,9])
    if NS[d]==3:
        np.testing.assert_array_equal(obs[:,:,2],obs[:,:,4])
    save(CACHE/f'{tag(d)}_{i}_score_{j}.npz',obs=obs,predicted=pr,initial=t.stack(cuts).cpu().numpy())
    print(tag(d),i,j,'seconds',round(monotonic()-tic,3),'peak MB',round(t.cuda.max_memory_reserved()/2**20,1))


def merge(d):
    # Store per-start scores, dosage, pressure, primary endpoint parameters and forecast examples.
    def join(kind,j,k):
        rows = [raw(d,i,kind,j)[k] for i in range(0,COUNT,GROUP)]
        return np.stack(rows) if k=='errors' else np.concatenate(rows)
    def allages(kind,k):
        return np.stack([join(kind,j,k) for j in range(len(AGES))],1)
    a = {k:allages('score',k) for k in ('obs','predicted','initial')}
    a.update({k:allages('live',k) for k in ('align','stats','zeros','errors','x')})
    w = join('live',1,'w')
    a.update(cut=allages('cut','state'),end=w[:,GRID.index(4096)],early=w[:,GRID.index(32),ARMS.index('J')],
             pred=join('pred',1,'w')[:,GRID.index(32)],init=initseed(d)+np.arange(COUNT))
    save(HERE/f'{tag(d)}.npz',**a)


if __name__=='__main__':
    command,d = sys.argv[1],int(sys.argv[2])
    if command=='score':
        indices = list(map(int,sys.argv[3:])) or range(0,COUNT,GROUP)
        for i in indices:
            for j in range(len(AGES)):
                group(d,i,j)
    elif command=='merge':
        merge(d)
    else:
        raise ValueError(command)
