"""Post-score assessment of the polar timestep and the early sign race."""
import sys
import numpy as np

from common import load,save,paired,take,digest,time,supports,WARM
from pulse import initial,integrate,radius,field,CONTRAST,TIMES
from behavior import stat


def predict(z):
    w,q = initial(z,24.)
    return np.stack([integrate(w,q,WARM,b)[0][:,:,-1] for b in (1,8)],axis=1)


def acquire(z):
    radius()
    field()
    tick = time.process_time()
    chunks = [take(z,slice(i,i+8)) for i in range(0,len(z['seed']),8)]
    ends = np.concatenate(list(paired(predict,chunks)))
    print('forecast CPU',time.process_time()-tick)
    return dict(seed=z['seed'],w=ends)


def gap(y):
    return (y==0)@CONTRAST


def assess(z):
    n = len(z['seed'])
    f = take(load('forecast'),slice(n))
    blind = load('blind')['side'][:n]
    true = load('pulse')['grid'][:n,-1]
    np.testing.assert_array_equal(f['seed'],z['seed'])
    t = gap(true)
    print('exploratory resolution n, hash and observed Delta',n,digest(z),t.mean())
    u = supports(z['w'])
    core = f['grid'][:,-1]
    for tag,a in [('every step',u[:,0]),('every 4',core),('every 8',u[:,1]),('every 8 placeholder signs',blind)]:
        x = gap(a)
        print(tag,'mean forecast, per-assignment accuracy, MSE',x.mean(),(a==true).mean(),((x-t)**2).mean())
        stat('forecast bias '+tag,x-t)
        stat('MSE gain vs every 4 '+tag,(gap(core)-t)**2-(x-t)**2)
    stat('change of signs, same block 8',gap(blind)-gap(u[:,1]))
    stat('change of block 4 to 8, same signs',gap(u[:,1])-gap(core))
    stat('change of block 4 to 1, same signs',gap(u[:,0])-gap(core))


def race(f,z):
    # One early conflict in a two-cell model yields one observation per pulse pattern.
    g = z['change'][:,:4,0]
    g = np.where(g>0,g,4097)
    w = f['start']
    sel = w[:,:2]*(w[:,8:]-w[:,6:8])>0
    row,cell = np.nonzero(sel)
    print('initial conflicts all cells, starts',len(row),np.any(sel,1).sum())
    for a,b,label in [(1,0,'input only'),(0,1,'output only'),(1,1,'both'),(0,0,'neither')]:
        i,j = np.where(a,cell,1-cell),np.where(b,cell,1-cell)
        x = g[row,2*i+j,cell]
        y = g[row,2*i+j,cell+2]
        print(label,'input first, output first, simultaneous, neither by 4096',
              (x<y).sum(),(y<x).sum(),((x==y)&(x<=4096)).sum(),((x==y)&(x>4096)).sum())
    for name in ['pulse','alternate']:
        data = z if name=='pulse' else load(name)
        for i,t in enumerate(TIMES[:data['snaps'].shape[1]]):
            if t not in (1024,2048,8192,16384,32768):
                continue
            y = (supports(data['snaps'][:,i])==0).astype(float)
            print(name,'strict both by assignment and ordinary',t,y.sum(0))
            stat(f'{t} Same vs ordinary',y[:,[0,3]].mean(1)-y[:,4])
            stat(f'{t} Cross vs ordinary',y[:,[1,2]].mean(1)-y[:,4])


if __name__=='__main__':
    f = load('forecast')
    if len(sys.argv)>1:
        n = int(sys.argv[1])
        z = acquire(take(f,slice(n)))
        if n==128:
            save('stability',z)
    else:
        z = load('stability')
        idx = [0,63,127]
        np.testing.assert_array_equal(predict(take(f,idx)),z['w'][idx])
        print('numerical step replay exact')
        assess(z)
        race(f,load('pulse'))
