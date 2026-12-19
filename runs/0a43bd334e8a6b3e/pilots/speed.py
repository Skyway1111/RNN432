import numpy as np
import area
from explore import dev,pairgrid
import center

w=dev(4)
for tab in (area.geometry(1),pairgrid(1,2420000)[0]):
    wide=area.solve(w,tab,4000000,4,True,"wide")
    count=5
    for name in ("sheet","curve","dense","clang","cdense"):
        result=[]
        for j in range(count):
            q,d,t=(area.solve(w,tab,4000000,4,True) if name=='sheet' else
                   center.solve(w,tab,detail=True,name=name))
            result.append(t/w.size*432/len(tab))
        assert (q[...,2]==len(tab)).all()
        print(len(tab),name,round(np.median(result),1),'ns', 'cost',int(q[...,1].mean()),
              'abs maxima',np.abs(q[...,0]-wide[0][...,0]).max(),np.abs(d[...,:3]-wide[1][...,:3]).max())
