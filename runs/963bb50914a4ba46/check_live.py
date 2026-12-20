from common import *
from live import scenarios,MAIN,EXTRA,block

def test():
    s=initial(KEY)
    tiny=gen(5607999,512)
    inputs=[gen(5607990,16),gen(5607991,16)]
    w=np.empty((1,432),dtype='f')
    h=np.empty((1,2),dtype='u2')
    block(s,h,w,0,tiny,inputs)
    print('smoke hits',h)
    assert np.array_equal(h[0],[score(s,x)[1] for x in inputs])
    for j in range(2):
        f=dict(scenarios(j,MAIN+EXTRA))
        for k in 'OBUGLXSWR':
            assert np.all(f[k+'+']!=f[k+'-'])
        assert np.array_equal(f['B+'],mask(f'o{1-j}'))
        assert f['I'] is None
    print('All critical order masks and complements checked on first two')
if __name__=='__main__': test()
