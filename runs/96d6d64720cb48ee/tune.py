from shape import *
from score import load,law,risk,within
d=load();pi=law(d)
y=np.moveaxis((d['count'][:,:,:,1].astype(float)*pi[:,:,None]).sum(-1)/512,2,0)
y=y[:,:,1,:96]
for m,l in [(3,0),(3,1),(3,2),(4,2),(5,2),(6,2),(8,2),(8,6),(10,3),(12,6),(16,6)]:
    vals=[];price=[]
    for i in range(6):
        w=d['w'][i,1,1];ctx=d['ctx'][i,1,:96]
        p,c=shape(w,ctx,m,0,l)
        vals.append((p*pi[i,1,:96]).sum(-1))
        price.append(c)
    a=np.array(vals)
    cm=np.array(price)[:,:,0]
    r=risk(a.mean(-1),y.mean(-1))
    rs=risk(a,y)
    u=(y.mean(0)-y[0]*y[1])
    print(m,l,'MSE,slot,price,ratio vs iid conditional, slot',r.mean(),rs.mean(),cm.mean(),
          r.mean()/((y.mean((0,-1))-y[0].mean(-1)*y[1].mean(-1))*2880/cm).mean(),rs.mean()/(u*2880*6/cm[...,None]).mean(),flush=True)
