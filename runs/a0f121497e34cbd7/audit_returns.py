"""Restart all released arms in a different order, including both controls in the same job."""
from acquire import *
from experiment import paired_array

ORDER = ('far','zD','K','J','N','zK','D','adj','zJ')


def check(terms=0):
    ordinary = data(HERE/'ordinary.npz')
    active = data(HERE/'active.npz')
    assert set(ORDER)==set(('N',*LONG))
    by_name = ['N',*active['arms']]
    assert by_name==list(ARMS)
    if terms:
        from train import Chain,resources
        assert terms in (1,2,3)
        ages = RETURN[:terms]
        weights = [paired_array(t) for t in ages]
        tr = Chain(GROUP,ORDER)
    for offset in (0,GROUP):
        block = slice(offset,offset+GROUP)
        v = data(path('active',offset))['state']
        for name in ORDER:
            idx = by_name.index(name)
            start = active['w'][block,idx-1,-1] if idx else ordinary['earlier'][block,GRID.index(STOP)]
            np.testing.assert_array_equal(v[:,idx,0],start)
        print('checked starting parameters for',offset,ORDER)
        if not terms:
            continue
        order = [by_name.index(a) for a in ORDER]
        tr.start(v[:,order],STOP,int(ordinary['data_keys'][offset,2]))
        z = tr.frames(ages)
        for i,age in enumerate(ages):
            np.testing.assert_array_equal(z['x'][:,i],ordinary['x'][block,GRID.index(age)-1])
            for j,name in enumerate(ORDER):
                np.testing.assert_array_equal(z['w'][:,j,i],weights[i][name][block],err_msg=name)
        print('exact restarts',offset,ages,digest(z['w']))
    if terms:
        resources()


if __name__=='__main__':
    check(*map(int,sys.argv[1:]))
