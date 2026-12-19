"""Measure actual choices, incorrect destinations and distributions by learner."""
from time import process_time
import sys
from spec import *
from transfer import *

AGES = (4096,CUT,16384,32768,STOP,131072,262144,524288,END)
FOCUS = (16384,STOP,END)
PANEL = 4096
FINAL = 16384
CAL = 8192
PAIR = (32768,STOP,131072,END)


def stack(rows):
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def prune(d):
    return {k:v for k,v in d.items() if k not in ('base','true','tau','message','h','z','w','sender')}


def natural(weights,p,ages):
    ix = forecast(weights[CUT])
    rows = stack([prune(markers(weights[t],p,ix)) for t in ages])
    rows['ids'] = ix
    return rows


def fork(weights,p,ids,rescue=True):
    out = []
    native = None
    for name,w in weights.items():
        row = markers(w,p,ids,True)
        if name=='N':
            native = row
        c,j,k,r = ids
        short = prune(row)
        a,b = native['base'],row['base']
        short['agreement'] = np.r_[len(a),np.sum(a==b),np.sum(a!=p.y),np.sum((a==b)&(a!=p.y)),
                                   np.sum(b!=p.y),np.sum((b!=p.y)&(a==p.y))]
        short['timing'] = timing(w,p.x,c)
        short['edge_w'] = w.Wh[c,[j,k,c]]
        if rescue:
            for key,val in restore(native,row,p,ids).items():
                short['rescue/'+key] = val
        out.append(short)
    return stack(out)


def terminal(w,p,cal,sham):
    d = intervention(w,p,cal)
    d.update({'shift/'+k:v for k,v in shifts(w,p,cal,sham).items()})
    return d


def native_array():
    z = data(HERE/'ordinary.npz')
    np.testing.assert_array_equal(z['init'],FIRST+np.arange(COUNT))
    np.testing.assert_array_equal(z['steps'],GRID)
    return np.concatenate((z['earlier'],z['W'][:,None]),axis=1)


def paired_array(age):
    native = native_array()[:,GRID.index(age)]
    out = dict(N=native)
    src = [HERE/'active.npz'] if age<=STOP else sorted(HERE.glob('late?.npz'))
    for fn in src:
        z = data(fn)
        for name,v in zip(z['arms'],z['w'].transpose(1,0,2,3)):
            if age in z['steps']:
                out[str(name)] = v[:,list(z['steps']).index(age)].copy()
    return out


def save(name,rows,**meta):
    file = HERE/(name+'.npz')
    raw = stack(rows)
    raw.update(meta)
    if file.exists():
        old = data(file)
        assert set(old)==set(raw)
        for k,v in raw.items():
            np.testing.assert_array_equal(old[k],v,err_msg=k)
        tag = 'REPLAY'
    else:
        tmp = CACHE/(name+'.npz')
        np.savez_compressed(tmp,**raw)
        tmp.rename(file)
        tag = 'SAVE'
    print(tag,name,digest(*raw.values()),'starts',len(rows),'CPU',round(process_time(),2))


def acquire(task,age=None,repeat=False):
    w = native_array()
    grid = AGES
    size = COUNT
    if task=='paired':
        arr = paired_array(age)
        size = min(len(z) for z in arr.values())
        assert size>0 and len(arr)>1
    if repeat:
        size = min(size,GROUP)
    rows = []
    for i in range(size):
        if task=='natural':
            p = Panel((2176001 if repeat else 2170000)+i,PANEL)
            q = natural({t:unpack(w[i,GRID.index(t)]) for t in grid},p,grid)
        elif task=='terminal':
            p = Panel((2176201 if repeat else 2171000)+i,FINAL if age==END else PANEL)
            cal = gaussian((2176401 if repeat else 2174000)+i,CAL)
            q = terminal(unpack(w[i,GRID.index(age)]),p,cal,(2176601 if repeat else 2175000)+i)
        elif task=='paired':
            p = Panel((2176001 if repeat else 2170000)+i,PANEL)
            ids = forecast(unpack(w[i,GRID.index(CUT)]))
            q = fork({name:unpack(v[i]) for name,v in arr.items()},p,ids,age in (STOP,END))
        else:
            raise ValueError(task)
        rows.append(q)
        if (i+1)%32==0:
            print(task,age,i+1,'CPU',round(process_time(),2))
    meta = dict(ages=np.array(grid)) if task=='natural' else dict(age=age)
    if task=='paired':
        meta.update(arms=np.array(list(arr)))
    save(task+(str(age) if age else '')+('_repeat' if repeat else ''),rows,**meta)


def smoke():
    z = data(CACHE/'dev.npz')
    p = Panel(DEV+990,2048)
    cal = gaussian(DEV+991,4096)
    for i in range(3):
        weights = {arm:unpack(z['w'][i,k,-1]) for k,arm in enumerate(ARMS)}
        q = natural({CUT:unpack(z['cut'][i,0]),STOP:weights['N']},p,(CUT,STOP))
        s = fork(weights,p,z['ids'][i])
        t = terminal(weights['N'],p,cal,DEV+992+i)
        for row in (q,s,t):
            assert all(np.isfinite(v).all() for v in row.values())
        assert t['shift/copy'][5]>0 and t['shift/copy'][6]==0
        assert np.all(s['rescue/marginal'][:,15]==s['rescue/native'][:,15])
        np.testing.assert_array_equal(q['edge'][-1],s['edge'][0])
        print('dev',i,'assay, marginal, copy and sender checks pass',digest(*s.values()),'CPU',round(process_time(),2))


if __name__=='__main__':
    if sys.argv[1]=='smoke':
        smoke()
    else:
        acquire(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 and sys.argv[2]!='repeat' else None,
                sys.argv[-1]=='repeat')
