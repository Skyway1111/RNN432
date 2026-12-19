"""Compute fixed-panel endpoint metrics and paired decisions. No selection by outcomes."""
import sys
import time
import resource
from common import *
from probe import analyse,probe,make,strength,choice

ARMS = 'NRSCBUVDFMLGHAZW'
AFTER = 'NRSBCAZ'
NROW,NIID = 2048,8192
TIMES = (8193,8256,8704,12288,16384,20480,24576,28672,32768)
MORE = (33792,36864,40960,49152,65536)
PAIRS = ('NR','SR','CS','ZA','HG','VR','UR','NB','DR','LM','RW','NS')
EXTRA = ('NR','SR','CS','ZA','NB','NS','NX')


def panels():
    return [make(1710000+i,NROW,NIID) for i in range(2)]


def pairs(picks,x,arms,combo):
    y = x.argsort(1)[:,-2]
    h = x[:,8]>x[:,:8].max(1)
    hl = h&(x[:,9]<np.partition(x[:,:8],6,axis=1)[:,6])
    out = []
    for a,b in combo:
        z,v = picks[arms.index(a)],picks[arms.index(b)]
        terms = [z!=v,(z==y)&(v!=y),(z!=y)&(v==y),(z!=v)&(z!=y)&(v!=y)]
        out.append([q[part].mean() for part in [slice(None),h,hl] for q in terms])
    return out


def measure(W,sites,panels,arms,combo):
    assert W.shape==(len(sites),len(arms),432)
    metrics,scores,events = [],[],[]
    for ws,ix in zip(W,sites):
        metrics.append([])
        for w in ws:
            a = strength(w,ix)
            metrics[-1].append(list(a.values()))
        split,swap = [],[]
        for q,x in panels:
            ref = None
            choose,vals = [],[]
            for w in ws:
                obs,z = analyse(w,ix,(q,x),ref)
                vals.append(list(obs.values()))
                choose.append(z)
                if ref is None:
                    ref = z
            assert np.isfinite(vals).all()
            split.append(vals)
            swap.append(pairs(choose,x,arms,combo))
        scores.append(split)
        events.append(swap)
    return dict(meta=np.array(metrics),names=np.array(list(a)),score=np.array(scores),fields=np.array(list(obs)),
                swaps=np.array(events),pairs=np.array(combo))


def selected_rows(w,ix):
    row = 16+16*ix[:,1:4]+ix[:,0:1]
    return np.take_along_axis(w,row[:,None,None,:],-1)


def trajectories(w,sites):
    # Invariant strengths on a regular grid and on the early direct responses.
    rows = []
    for variants,ix in zip(w,sites):
        row = []
        for ws in variants:
            trace = []
            for frame in ws:
                obs = strength(frame,ix)
                trace.append(list(obs.values()))
            row.append(trace)
        rows.append(row)
    return dict(growth=np.array(rows),values=selected_rows(w,sites),measures=np.array(list(obs)))


def take(stage,first):
    with np.load(CACHE/f'{stage}_{first}.npz') as z:
        w,log,x,src = (z[k] for k in ('w','log','x','state'))
    np.testing.assert_array_equal(w[:,:,-1],src[:,:,0])
    return w,log,x


def calibrate():
    t = time.process_time()
    with np.load(CACHE/'devpred.npz') as z:
        sites = z['sites']
    prev = previous()
    archive,logs,x = take('archive',813000)
    chunk = 3
    vals = measure(archive[:chunk,:,-1],sites[:chunk],panels(),ARMS,PAIRS)
    v = trajectories(archive[:chunk],sites[:chunk])
    np.testing.assert_array_equal(v['growth'][:,:,-1],vals['meta'])
    np.testing.assert_array_equal(vals['names'],v['measures'])
    print('Archive check at two full panels',chunk,'x16',digest(*v.values(),*vals.values()))
    print('Cost CPU',time.process_time()-t,'RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    print('Fields',vals['names'],vals['fields'],vals['pairs'])
    # Natural regularity test and stable labels, including rank boundary.
    assert prev.shape==(64,17,432) and v['values'].shape==(chunk,len(ARMS),len(TIMES),3)
    for key in ('log','score','meta','swaps','growth','values'):
        value = {**vals,**v,'log':logs}[key]
        assert np.isfinite(value).all()


def score(stage,first,ps,replay):
    with np.load(CACHE/'pred.npz') as z:
        sites = z['sites'][first-F:first-F+64]
    W,log,x = take(stage,first)
    if stage=='prefix':
        arms,combo = 'N',()
    elif stage=='active':
        arms,combo = ARMS,PAIRS
    else:
        assert stage=='release'
        arms,combo = AFTER+'X',EXTRA
        y,_,y_probe = take('repeat',first)
        assert y.shape[2]==len(TIMES)+len(MORE)
        W = np.concatenate([W,y[:,:,-len(MORE):]],axis=1)
    metrics = measure(W[:,:,-1],sites,ps,arms,combo)
    q = trajectories(W,sites)
    np.testing.assert_array_equal(q['growth'][:,:,-1],metrics['meta'])
    np.testing.assert_array_equal(q['measures'],metrics['names'])
    key = CACHE/f'score_{stage}_{first}.npz'
    data = dict(**metrics,**q,log=log,x=x)
    if stage=='release':
        extra = trajectories(y[:,:,:len(TIMES)],sites)
        data['again'] = extra['growth']
        data['xp'] = y_probe
    sign = digest(*data.values())
    if replay:
        with np.load(key) as z:
            for k,v in data.items():
                np.testing.assert_array_equal(v,z[k])
    else:
        assert not key.exists()
        np.savez_compressed(key,**data)
    print('reproduced' if replay else 'measured',stage,first,metrics['score'].shape,sign)


def main():
    if sys.argv[1]=='check':
        calibrate()
        return
    first,n = map(int,sys.argv[1:3])
    ps = panels()
    replay = 'replay' in sys.argv
    for i in range(first,first+n,64):
        for stage in sys.argv[3:]:
            if stage=='replay':
                continue
            t = time.process_time()
            score(stage,i,ps,replay)
            print('CPU',round(time.process_time()-t,3),'RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    main()
