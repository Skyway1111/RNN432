"""CPU class-order decisions for the fresh cohort, without the bottleneck scorer."""
from recount import count,run
from second import *
from score import METRICS

def verify(j,rep,n=GROUP):
    tic = monotonic()
    v = read(file('graded',j,65536,rep))['scores']
    with np.load(file('feedback',j,65536,rep)) as f:
        w = f['w']
    arms = {0:'Q',8:'FZOIXBrhobix',128:'FOQ'}
    seen,nt,mid = 0,0,0
    for i in range(n):
        q,y,x = panel(keys(j,i,2+rep),NQ,NI)
        np.testing.assert_array_equal(q.argsort(-1)[:,:,-2],y)
        for time,methods in arms.items():
            k = TIMES.index(time)
            for method in methods:
                for edit in ('D','T'):
                    a = LABELS.index(method+edit)
                    z,tied = count(w[i,k,a].astype(float),q,y)
                    assert z==v[i,k,a,METRICS.index('Y')]
                    seen += 1
                    nt += tied
        mask = x.argsort(-1)[:,-2]==9
        for code in ('BM','ZM'):
            a,k = LABELS.index(code),TIMES.index(8)
            yhat = run(x[mask],w[i,k,a].astype(float)).argmax(1)
            assert abs((yhat==9).mean()-v[i,k,a,METRICS.index('I')])<1e-14
            mid += 1
    print('CPU feedback',j,rep,'direct Y counts',seen,'ties',nt,'I hit rates',mid,'s',monotonic()-tic)

if __name__=='__main__':
    n,rep = map(int,sys.argv[1:])
    for j in range(COUNT//GROUP if n==GROUP else 1):
        verify(j,rep,n)
