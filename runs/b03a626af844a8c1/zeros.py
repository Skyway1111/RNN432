"""Repeat all grouped horizons after canonicalizing the sign of every zero."""
from base import CUDA, grouped, memory, np, setup, th, train
from panel import CACHE
from study import read


def check(seeds):
    sg,_ = read(seeds)
    count = th.zeros(len(seeds),device=CUDA,dtype=th.long)
    draw = train.draw

    def positive(keys,step):
        x = draw(keys,step)
        count.add_((x.view(th.int32)==-2147483648).sum((1,2)))
        return th.where(x==0,0.,x)

    try:
        train.draw = positive
        g = grouped(seeds)
    finally:
        train.draw = draw
    count.zero_()
    for t in sg[seeds[0]]:
        g.advance(int(t)-g.age)
        reference = np.stack([sg[s][t][1] for s in seeds])
        assert np.array_equal(g.state().view('u4'),reference.view('u4')), t
    expected = []
    for s in seeds:
        with np.load(CACHE/f'progress-{s}.npz') as a:
            expected.append(int(a['audit'][3]))
    assert count.tolist()==expected
    print('raw W m v bits exact, n, through, zero edits',len(seeds),g.age,count.tolist())


if __name__=='__main__':
    setup()
    for lo,hi in [(3,16),(1,3),(0,1)]:
        check(list(range(5551000+lo,5551000+hi)))
    memory()
