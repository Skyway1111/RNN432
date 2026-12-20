"""Forecast archive. No access to suffix or scheduled accuracy panels."""
import hashlib
import numpy as np
from study import HERE,load,cost,digest

if __name__=="__main__":
    sig=hashlib.sha256()
    table=[]
    for i in range(80):
        p=load(HERE/".tmp"/f"pre{i}.npz")
        fields=["sc","quart","mixedfit","factors","out"]
        s=digest(np.concatenate([p[f].ravel() for f in fields]))
        sig.update(bytes.fromhex(s))
        x=p["sc"][4,:,0]
        table.append(x)
        print(5650000+i,s,*[f"{q:.8f}" for q in x],np.sign([x[0]-x[1],x[0]-x[2],x[2]-x[1]]).astype(int))
    print("joint SHA256",sig.hexdigest())
    e,h,o=np.array(table).T
    print("mean refit A E,H,I",np.mean(table,axis=0))
    for name,x in zip(["E-H","E-I","I-H"],[e-h,e-o,o-h]):
        print(name,"prediction positive, zero, negative",(x>0).sum(),(x==0).sum(),(x<0).sum())
    cost()
