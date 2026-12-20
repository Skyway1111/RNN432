"""New independent cohort, native past available up to (not including) the forecast suffix."""
from train import *

T0,AGE,SPAN=122880,131072,8192
NEW,CNT=5475000,256

def start():
    c=Trainer(GROUP)
    for k in range(CNT//GROUP):
        tic=monotonic()
        c.reset(initial(NEW+GROUP*k,GROUP),0,NEW+300+k)
        c.advance(T0)
        assert c.t.item()==T0
        s=c.state()[:,0]
        assert np.isfinite(s).all()
        save(f'past{k}',s=s,x=c.probe())
        print('prefix group',k,'elapsed',monotonic()-tic)
    usage()

if __name__=='__main__':
    start()
