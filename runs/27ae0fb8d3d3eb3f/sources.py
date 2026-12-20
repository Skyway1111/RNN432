"""Fresh starts and two independent ordinary eight-step continuations."""
from train import *

if __name__=='__main__':
    trainer = Chain(GROUP)
    for j in range(COUNT//GROUP):
        trainer.reset(init(START+7000+j*GROUP,GROUP),0,START+7200+j)
        trainer.advance(65536)
        s = trainer.state()[:,0]
        states = [s]
        xs = []
        for key in (START+7300+j,START+7400+j):
            trainer.reset(s,65536,key)
            trainer.advance(8)
            states.append(trainer.state()[:,0])
            xs.append(trainer.probes())
        store(file('sources',j),s=np.stack(states,1),x=np.stack(xs,1))
    resources()
