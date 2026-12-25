import sys; sys.path[:0]=["/tmp/lh/why","/tmp/lh"]; import numpy as np; from traits import traits
z=np.load("/tmp/lh/why/lives.npz"); ages=z["ages"]; W=z["W"]; T=[traits(W[:,k]) for k in range(len(ages))]
np.savez("/tmp/lh/why/census.npz",names=list(T[0]),v=np.stack([[t[k] for k in T[0]] for t in T]),ages=ages,curve=z["curve"],clock=z["clock"])
