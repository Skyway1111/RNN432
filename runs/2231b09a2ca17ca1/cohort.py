"""Held starts. Synchronized treatment arms and runs in renewable sections."""
import sys
from spec import *
from target import TREAT

COUNT, GROUP = 512,64
MAIN = TREAT+('D/DC',)
SELECT = ('P','Q','PD','QD','DP','DQ','X','Y','G','Z','I','D/P','D/Q','D/DP','D/DQ',
          'DPo','DQo','DPh','DQh','D')
TICKS = (128,256,512,768,1024,1536,2048,2560,3072,3584,4096,5120,6144,7168,8192,
         10240,12288,14336,16384,20480,24576,32768,40960,49152,65536)
LOCAL = (1024,4096,16384,65536)
MARKS = (512,1024,4096,8192,16384,65536)
PLAN = ('main','select')
SETS = (MAIN,SELECT)


def panel(i):
    return masks([PROBE+1000,i],GROUP)


def file(key,i):
    return CACHE/f'{key}{i}.npz'


def run(ch,i,kind,dev=False):
    from train import init,monotonic
    start = monotonic()
    x = init((DEV+500 if dev else INIT)+i,ch.n)
    mask = masks(DEV+787,ch.n) if dev else panel(i)
    ch.start(x,0,DEV+510 if dev else TRAIN+i,mask)
    end = (2048 if dev else 65536 if kind=='main' else 16384)
    grid = [t for t in TICKS if t<=end]
    out = ch.frames(grid,[t for t in MARKS if t<=end])
    arms = ch.arms
    for j,arm in enumerate(arms):
        if '/' in arm:
            donor = arms.index(arm.split('/')[1])
            q = out['stats'][:,j,:,:2]
            ref = out['stats'][:,donor,:,:2]
            if not np.allclose(q,ref,atol=1.e-6,rtol=.001):
                print('ALERT length mismatch',arm,np.max(abs(q-ref)))
    print(kind,i,'starts',ch.n,'arms',len(arms),'through',end,
          'seconds',round(monotonic()-start,3),'finite',np.isfinite(out['w']).all())
    return dict(mask=mask,arms=np.array(arms),steps=np.array(grid),**out)


def audit():
    from train import Chain,resources,init,policy
    first = run(Chain(4,MAIN),0,'main',True)
    sel = run(Chain(4,SELECT),0,'select',True)
    old = load(CACHE/'dev32_65536.npz')
    np.testing.assert_array_equal(first['x'],sel['x'])
    np.testing.assert_array_equal(first['state'][:,MAIN.index('D')],sel['state'][:,SELECT.index('D')])
    tr = Chain(4,tuple(reversed(SELECT)))
    flip = run(tr,0,'select',True)
    np.testing.assert_array_equal(sel['state'],flip['state'][:,::-1])
    np.testing.assert_array_equal(sel['stats'],flip['stats'][:,::-1])
    # On a common state first gradient, mixed v should be exactly a splice.
    tr.start(init(DEV+500,4),0,DEV+310)
    tr.advance(1)
    st=tr.state()
    for base in ('DP','DQ'):
        d,j = [tr.arms.index(k) for k in ('D',base)]
        for s,p,q in [('o',d,j),('h',j,d)]:
            k=tr.arms.index(base+s)
            np.testing.assert_array_equal(st[:,k,:2],st[:,d,:2])
            np.testing.assert_array_equal(st[:,k,2,:272],st[:,p,2,:272])
            np.testing.assert_array_equal(st[:,k,2,272:],st[:,q,2,272:])
    print('mixed blocks, anchor and D exact, reversed SELECT and matched-step replay pass')
    resources()


def training(kind,start,end):
    from train import Chain,resources
    ch = Chain(GROUP,SETS[PLAN.index(kind)])
    for i in range(start,end,GROUP):
        d = run(ch,i,kind)
        if kind=='select':
            main = load(file('main',i))
            np.testing.assert_array_equal(main['mask'],d['mask'])
            np.testing.assert_array_equal(main['x'][:,:len(d['steps'])],d['x'])
            np.testing.assert_array_equal(main['w'][:,MAIN.index('D'),:len(d['steps'])],
                                          d['w'][:,SELECT.index('D')])
            print('exact held inputs and D weights',i)
        put(file(kind,i),**d)
    resources()


if __name__=='__main__':
    if sys.argv[1]=='audit':
        audit()
    elif sys.argv[1] in PLAN:
        training(sys.argv[1],*map(int,sys.argv[2:]))
