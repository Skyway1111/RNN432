"""Read raw forecasts and integer half counts directly, using exact spacings."""
from reference import *
from score import primary

def raw():
    with np.load(TMP/'lock.npz') as z:
        q,x,names=z['q'],z['x'],list(z['names'])
    r,t=x[:,1]**2,x[:,2]**2
    mass=np.stack([r,(1-r)*t,(1-r)*(1-t)],1)
    p,g,y,cost,extra=[],[],[],[],[]
    for i in range(J*6):
        with np.load(loc('forecast',i)) as z:
            pred,w=z['p'],z['work']
        with np.load(loc('truth',i)) as z:
            count,rw=z['grid'],z['raw']
        p.append((pred*mass[:,None,None,:]).sum((1,2,3))@q.T/1680)
        g.append(np.stack([(h*mass[:,None,None,:]).sum((1,2,3))@q.T/(1680*DRAWS) for h in count],1))
        y.append(rw/RAW)
        cost.append([w[row!=0,:3].sum()+32768 for row in q])
        extra.append([w[row!=0].sum()+32768+(row!=0).sum()*8192 for row in q])
    p,g,y,cost=map(np.array,(p,g,y,cost))
    a,b=g.transpose(2,0,1)
    u,v=y.T[:,:,None]
    metrics=dict(total=(p-u)*(p-v),d=(p-a)*(p-b),o=(a-u)*(b-v),mix=(p-a)*(b-v)+(p-b)*(a-u),
                 work=cost,dense=np.array(extra),iid=((u+v)/2-u*v)/np.floor(cost/2880))
    print('Unrounded raw array independent calculation. Label weights z_R², R z_T², RT. Total, projection, outer, 2cross, total/iid')
    for j,name in enumerate(names):
        print(name,*[metrics[k][:,j].mean() for k in ('total','d','o','mix')],metrics['total'][:,j].mean()/metrics['iid'][:,j].mean())
    primary(metrics,names)
    np.savez(TMP/'direct_stats.npz',p=p,g=g,y=y,**metrics)

if __name__=='__main__': raw()
