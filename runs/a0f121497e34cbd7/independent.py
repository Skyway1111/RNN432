"""Independent post-release streams from exactly the same state and optimizer history."""
import sys
from acquire import BREAKS,path,put
from experiment import *

NAMES = ('N','J','K','D')
SECOND = (2164000,2164200,2164400,2164600)


def run(count,start,end):
    from train import Chain,resources
    assert 2<=start<end<=6 and count in (1,2,3,4)
    names = NAMES[:count]
    if start==2:
        state = data(path('active',0))['state'][:,[ARMS.index(k) for k in names]]
    else:
        state = data(path('second',0,start-1))['state']
    tr = Chain(GROUP,names)
    for j in range(start,end):
        t,u = BREAKS[j:j+2]
        tr.start(state,t,SECOND[j-2])
        out = tr.frames([a for a in GRID if t<a<=u])
        put(path('second',0,j),**out)
        state = out['state']
    resources()


def pack():
    out = [data(path('second',0,j)) for j in range(2,6)]
    w = np.concatenate([z['w'] for z in out],axis=2)
    x = np.concatenate([z['x'] for z in out],axis=1)
    print('unique probes',len(np.unique(x.reshape(-1,10),axis=0)),'of',x.size//10)
    put(HERE/'second.npz',w=w,x=x,steps=np.array(RETURN),arms=np.array(NAMES[:w.shape[1]]),
        seeds=np.array(SECOND))


def score():
    z = data(HERE/'second.npz')
    orig = paired_array(END)
    weights = z['w'][:,:,-1]
    ids = data(HERE/'active.npz')['ids']
    rows = []
    for i in range(len(weights)):
        p = Panel(2170000+i,PANEL)
        v = []
        for l,arm in enumerate(z['arms']):
            for src in (orig[arm][i],weights[i,l]):
                m = markers(unpack(src),p,ids[i])
                v.append({k:m[k] for k in ('c','cp','E','Ep','edge','model_acc','base','true')})
        rows.append(stack(v))
    save('independent',rows,arms=z['arms'])


if __name__=='__main__':
    name = sys.argv[1]
    dict(run=run,pack=pack,score=score)[name](*map(int,sys.argv[2:]))
