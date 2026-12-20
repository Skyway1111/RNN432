"""Inspect a development return, without loading a held result."""
from study import load,HERE,cost
import numpy as np
from probe import NAMES
a=load(HERE/".tmp"/"tail1000.npz")
print("dev i1000")
for j,name in enumerate(NAMES):
    print(name,"shock,512,2048",a["extra"][[0,1,-1],j].mean(-1)/16384)
print("cost by arm and stage",a["tailtime"][:,:,:,0].sum((0,2)),a["evaltime"][:,0].sum(),a["draw"][:,0].sum())
print("largest yoke deviation",a["match"][:,:,-1,-1].max())
cost()
