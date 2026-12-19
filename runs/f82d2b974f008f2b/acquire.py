"""Forecasts and live paths write separately. Each grouped draw has independent start rows."""
import sys
from train import *


def location(d,i,kind,j):
    return CACHE/f'{tag(d)}_{i}_{kind}_{j}.npz'


def cuts(d,i,group=GROUP):
    tr = Chain(d,('N',),group)
    tr.reset(init(d,initseed(d)+i,group),0,source(d,i,0))
    last = 0
    for j,age in enumerate(AGES):
        tr.advance(age-last)
        state = tr.state()[:,0]
        np.testing.assert_array_equal(state[...,d:d+d*d],state[...,-d*d:])
        save(location(d,i,'cut',j),state=state,x=tr.x[:,[0,511,1023]].cpu().numpy())
        last = age
    resources()


def path(d,i,kind,j):
    age = AGES[j]
    s = data(location(d,i,'cut',j))['state']
    tr = Chain(d,PREDS if kind=='pred' else ARMS,len(s))
    tr.reset(s,age,source(d,i,j+1))
    grid = GRID[:3] if kind=='pred' else GRID
    out = tr.frames(age,grid)
    if kind=='live':
        p = data(location(d,i,'pred',j))
        np.testing.assert_array_equal(p['w'][:,:,[0,-1]],out['w'][:,:3,[0,-1]])
        np.testing.assert_array_equal(p['x'],out['x'][:,:3])
        if NS[d]==3:
            a,e,o,f = unpack(out['w'],d)
            np.testing.assert_array_equal(e[:,:,2],f[:,:,4])
            np.testing.assert_array_equal(f[:,:,2],e[:,:,4])
        assert out['errors'][:2].max()<2e-6
    save(location(d,i,kind,j),**out)
    resources()


def run(d,kind,indices,epochs):
    for i in indices:
        tic = monotonic()
        if kind=='cut':
            cuts(d,i)
        else:
            for j in epochs:
                path(d,i,kind,j)
        print(tag(d),kind,i,'elapsed',round(monotonic()-tic,3))


if __name__=='__main__':
    kind,d = sys.argv[1],int(sys.argv[2])
    assert kind in ('cut','pred','live')
    indices = list(map(int,sys.argv[3:])) or range(0,COUNT,GROUP)
    run(d,kind,indices,range(len(AGES)))
