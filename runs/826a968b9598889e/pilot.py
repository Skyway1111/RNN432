"""Quick diagnostics for unusual development trajectories."""
import numpy as np
from base import read
from flow import Point, design, inverse
from develop import load
from base import panel, CUT


def dev_rows():
    L,Q,F,X = load("score","L dynamic fixed aux")
    p1,p2,metric,s = load("pred","L first top s")
    print("i rmsL mseH mseQ peak_H peak_true min_input max_input max_vscale sZ sN")
    for j in range(-16,0):
        i = j+16
        a = L[i,0,0,1:]
        st = read("cut",j)["A"]
        print(j,np.round([np.mean(a*a)**.5,np.mean((a-p1[i,0,1:])**2),np.mean((a-Q[i,0,0,1:])**2),
                          metric[i,0]*.00245,np.max(abs(a)),np.min(abs(st[0][:16])),np.max(abs(st[0][:16])),
                          np.max(inverse(st[2],CUT)), *s[i,:2]],5))


from surface import sites


def dev_sites():
    for i in range(-16,0):
        s = read("cut",i)
        f = read("pred",i)
        x, y = design(panel(i,4),14)
        a,b = (Point(s[k][0],x) for k in ("A","B"))
        p = inverse(s["A"][2],CUT)
        hy = f["hyp"]
        hy /= (hy*p)@hy * ((s["B"][0]-s["A"][0]) @ f["h"] @ (s["B"][0]-s["A"][0]))
        signed, absolute, count = sites(a,b,y[0]-y[1],p*hy)
        print(i,"total",round(signed.sum(),3),"by t",signed.sum(1).round(3),"k",signed.ravel()[np.abs(signed).ravel().argsort()[-4:]].round(3),"max",np.unravel_index(abs(signed).argmax(),signed.shape))


if __name__ == "__main__":
    dev_rows()
    dev_sites()
