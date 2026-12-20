"""Cheap preflight on the first eight development starts only."""
import numpy as np
from paths import load, stats
from panels import observe, panels

x = panels("pilot")
y = x.argsort(1)[:,-2]
w, n = load("pilot1"), load("pilot0")[:,None]
true = observe(w,x)[0].argmax(-1)
print("target accuracy",(true==y).mean((0,2)))
for name,keys in [("U",["U"]),("C",["C"]),("J",["J"]),("E","AB"),("K","DF"),("persistent",["Dp","Fp"])]:
    v = np.stack([load("pilot"+k) for k in keys])
    z,d = observe(v,x)
    p = z.argmax(-1)
    sse = ((v.mean(0)-w)**2).sum((0,2))/((n-w)**2).sum((0,2))
    print(name,"W/freeze",sse,"same",(p==true).mean((0,1,3)),"detector consensus",(d[0]==d[-1]).mean(0))
print(stats())
