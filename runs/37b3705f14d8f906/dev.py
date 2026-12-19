"""Exploratory pilot summaries only."""
import numpy as np
from base import read


def summary(n=8):
    rows = [read("score2_",i) for i in range(-1,-n-1,-1)]
    for k in rows[0]:
        raw = np.array([v[k] for v in rows])
        m = raw.mean(0)
        if k.endswith("D/Z") and k.startswith(("128/","256/")):
            print(k,round(1e3*m,3), np.round(raw*1e3,3))
        if k.endswith("/count") and k.startswith(("16/forecast","128/forecast","128/actual","128/unseen","256/keep","128/clamp","16/clamp")):
            print(k,np.round(np.r_[m[0,:2]/m[1,:2],m[2,:2]/m[3,:2],m[3,0],m[4,0]],4))
    print("rare",np.stack([v["rare"] for v in rows]).sum(0))
    print("stability",[round(float(read("prior",i)["stability"]),2) for i in range(-1,-n-1,-1)])


if __name__=="__main__":
    summary()
