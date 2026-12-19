from explore import *
from center import solve
w=dev(8)
tabs=area.geometry(8)
for x in (tabs,tabs[tabs[:,12]<8],tabs[tabs[:,12]==9]):
 a,d,ns=solve(w,x,detail=True,name='sec')
 print('n',len(x),ns/(w.size//432)/len(x),a[...,1].mean()/len(x))
 for rule in (3,7,15,31,32,35,39,63,64+3,64+31,128+31,128+63,256,256+3,256+7,256+31,512+7):
    b,q,t=solve(w,x,mode=rule,detail=True,name='sec')
    delta=(d-q)[...,:3].sum(-1)
    print(rule,round(t/(w.size//432)/len(x)),int(b[...,1].mean()/len(x)),round(np.mean(delta**2),5),
        np.round(np.mean(delta,axis=(1,2,3)),4),np.round(np.sqrt(np.mean(delta.mean(-1)**2)),4))
