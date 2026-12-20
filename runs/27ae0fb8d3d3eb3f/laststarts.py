from train import *

if __name__=='__main__':
    c = Chain(GROUP)
    for j in range(COUNT//GROUP):
        c.reset(init(START+300+GROUP*j,GROUP),0,START+500+j)
        c.advance(65536)
        s = c.state()[:,0]
        c.reset(s,65536,START+600+j)
        c.advance(8)
        store(file('last',j),w=np.stack([s[:,0],c.state()[:,0,0]],1),x=c.probes())
    resources()
