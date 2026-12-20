from train import *

if __name__=='__main__':
    c = Chain(GROUP)
    for j in range(COUNT//GROUP):
        c.reset(init(START+6000+j*GROUP,GROUP),0,START+6300+j)
        last = 0
        for age in AGES:
            c.advance(age-last)
            assert c.t.item()==age
            store(file('fresh',j,age),s=c.state()[:,0],x=c.probes())
            last = age
    resources()
