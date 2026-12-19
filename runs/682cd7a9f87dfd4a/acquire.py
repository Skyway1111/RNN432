"""Paired training blocks. Do not open outcomes until forecast and analysis are locked."""
import sys
from time import monotonic

from spec import *
from train import Trainer,initial,resources,setup,th

GROUP = 8
BLOCK = 32


def path(stage,i):
    return CACHE/f'{stage}{i:04}.npz'


def load(stage,i):
    with np.load(path(stage,i)) as z:
        return dict(z)


def record(stage,i,data,replay=False):
    now = digest(*data.values())
    if replay:
        old = load(stage,i)
        for key,val in data.items():
            np.testing.assert_array_equal(old[key][:len(val)],val)
        tag = 'REPLAY'
    else:
        assert not path(stage,i).exists()
        tmp = path('tmp'+stage,i)
        np.savez(tmp,**data)
        tmp.rename(path(stage,i))
        tag = 'SAVE'
    print(tag,stage,i,len(next(iter(data.values()))),now)


def branches(tr,states,sites,first,offset,grid=ACTIVE):
    tr.start(states,CUT,first+offset,sites)
    return tr.run(grid)


def release(tr,states,first,grid=RETURN):
    sub = states[:,[ARMS.index(a) for a in LATE]]
    tr.start(sub,STOP,first+6000)
    return tr.run(grid)


def pilot(kernel):
    from analytic import freeze
    n = GROUP
    first = DEV+400
    # Development RNG values entirely in 2017000..2019999.
    tr = Trainer(kernel,n)
    tr.start(initial(first,n),0,DEV+1100)
    states = tr.run(PRE)['state'][:,0]
    forecasts = freeze(states,DEV+300)
    print('dev cut and forecast hashes',digest(states),digest(*forecasts.values()))
    tr = Trainer(kernel,n,ARMS)
    start = monotonic()
    full = branches(tr,states,forecasts['sites'],first,1000)
    elapsed = monotonic()-start
    print('dev complete, arm count, seconds, us per update, digest',len(ARMS),elapsed,elapsed*1e6/tr.b/(STOP-CUT),digest(*full.values()))
    solo = Trainer(kernel,n)
    solo.start(states,CUT,first+1000)
    reference = solo.run(ACTIVE)
    np.testing.assert_array_equal(reference['x'],full['x'])
    np.testing.assert_array_equal(reference['state'][:,0],full['state'][:,0])
    np.testing.assert_array_equal(reference['w'][:,0],full['w'][:,0])
    print('N uninterrupted vs mixed N exactly on all 24576 updates at 8 logged times and terminal Adam')
    tr = Trainer(kernel,n,('N',)*len(LATE))
    tr.start(full['state'][:,[ARMS.index(a) for a in LATE]],STOP,DEV+2700)
    start = monotonic()
    after = tr.run(RETURN)
    elapsed = monotonic()-start
    print('dev release complete, seconds, us per update',elapsed,elapsed*1e6/tr.b/(END-STOP))
    for a in ('U','V'):
        solo.start(full['state'][:,ARMS.index(a)],STOP,DEV+2700)
        rep = solo.run(RETURN)
        np.testing.assert_array_equal(rep['state'][:,0],after['state'][:,LATE.index(a)])
        np.testing.assert_array_equal(rep['x'],after['x'])
    print('U,V exactly replayed after return, every array finite. Development only.')
    record('dev',0,dict(cut=states,sites=forecasts['sites'],**full))
    record('returnDev',0,after)


def process(kernel,stage,start,count,replay):
    assert start%BLOCK==0 and count>0
    num = GROUP if stage in ('active','repeat') else BLOCK
    assert count%num==0
    arm = {'pre':('N',),'active':ARMS,'late':('N',)*len(LATE),'repeat':REPEAT}[stage]
    tr = Trainer(kernel,num,arm)
    for i in range(start,start+count,BLOCK):
        tic = monotonic()
        first = FIRST+i
        if stage=='pre':
            tr.start(initial(first,num),0,first+2000)
            out = tr.run(PRE)
        elif stage=='late':
            out = release(tr,load('active',i)['state'],first)
        else:
            src = load('pre',i)['state'][:,0]
            sites = load('forecast',i)['sites']
            group = []
            for a in range(0,min(BLOCK,start+count-i),num):
                group.append(branches(tr,src[a:a+num],sites[a:a+num],first+a,
                                      4000 if stage=='active' else 8000))
            out = {k:np.concatenate([p[k] for p in group]) for k in group[0]}
        record(stage,i,out,replay)
        print('block seconds',round(monotonic()-tic,3))


def forecast(start,count):
    from analytic import freeze
    for i in range(start,start+count,BLOCK):
        data = load('pre',i)['state'][:,0]
        lock = freeze(data)
        record('forecast',i,lock)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='forecast':
        forecast(*map(int,sys.argv[2:4]))
    else:
        kernel = setup()
        if stage=='pilot':
            pilot(kernel)
        else:
            process(kernel,stage,*map(int,sys.argv[2:4]),len(sys.argv)>4)
        resources()
