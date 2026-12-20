"""Recount every fresh renewal comparison from direct class winners on CPU."""
from recount import count
from renew import *
from score import METRICS

def recount(j,rep,n):
    tic = monotonic()
    obs = read(file('retimed',j,0,rep))['scores']
    with np.load(file('deploy',j)) as f:
        w = f['w']
    ncheck = gaps = 0
    for i in range(n):
        x,y,_ = panel(seed(j,i,rep+2),NQ,NI)
        np.testing.assert_array_equal(x.argsort(-1)[:,:,-2],y)
        for time,labels in [(0,'AT WT BT A5T W5T VT HT CT AD WD wT jT'),(8,'AT WT')]:
            k = TIMES.index(time)
            for label in labels.split():
                a = LABELS.index(label)
                yhat,tied = count(w[i,k,a].astype(float),x,y)
                assert yhat==obs[i,k,a,METRICS.index('Y')]
                ncheck += 1
                gaps += tied
    print('CPU renewal',j,rep,ncheck,'tied',gaps,'s',monotonic()-tic)

if __name__=='__main__':
    n = int(sys.argv[1])
    for j in range(COUNT//GROUP if n==GROUP else 1):
        for r in (0,1):
            recount(j,r,n)
