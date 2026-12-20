"""Exploratory crossed substitutions at the observed GA endpoints."""
import sys
from time import process_time
from common import *
from report import Stats

LABELS=('initial','new midpoint','new difference','live','parallel','orthogonal','R only','a/O only')
STOPS=(8,32)

def cross(initial,live):
    c0=initial.mean(0)
    ct=live.mean(0)
    u=(initial[0]-initial[1])/2
    v=(live[0]-live[1])/2
    projection=u*((u@v)/(u@u))
    recur=np.zeros_like(v)
    recur[R]=v[R]
    offsets=[u,u,v,v,projection,v-projection,recur,v-recur]
    centers=[c0,ct,c0,ct,ct,ct,ct,ct]
    return np.stack([end for c,z in zip(centers,offsets) for end in (c+z,c-z)])

def run(name,n=None):
    from score import scores
    d=load(HOME/f'live_{name}.npz')
    t,j,m,_=d['config']
    n=n or len(d['ids'])
    vals=[]; checks=[]
    start=process_time()
    for i in range(n):
        x=stream(i,int(t),int(j)+4).standard_normal((m,9))
        row=[]
        for h in STOPS:
            a=list(d['taps']).index(h)
            path=d['weights'][i]
            z=cross(path[0,:2],path[a,:2])
            y,_=scores(z,x)
            ref=d['trajectory'][i,[0,a],:2,:3]
            err=abs(y[[0,1,6,7],:3].reshape(2,2,3)-ref).max()
            assert err<1.e-10,err
            checks.append(err)
            row.append(y[::2,:3]-y[1::2,:3])
        vals.append(row)
        if (i+1)%40==0: print('exchanged',i+1,'CPU',round(process_time()-start,3))
    z=np.stack(vals)
    print('max reconstruction error',max(checks))
    if n==len(d['ids']):
        store(HOME/f'exchange_{name}.npz',effects=z,checks=np.array(checks),labels=LABELS,taps=STOPS)

def report(name):
    d=load(HOME/f'exchange_{name}.npz')
    s=Stats(len(d['effects']),5499090)
    print('\nExploratory GA. Old and new branch midpoint crossed with old and new difference.',name)
    print('G and A paired effects. Last four controls use the new midpoint.')
    print('max reconstruction error',d['checks'].max())
    for h,z in zip(d['taps'],d['effects'].transpose(1,2,0,3)):
        for label,r in zip(d['labels'],z):
            print(h,f'{label:16}',s.mean(r[:,0]),s.mean(r[:,1]))
        old,mid,diff,live=z[:4]
        fields={'common drift':.5*(mid-old+live-diff),'differential':.5*(diff-old+live-mid),
                'interaction':live-diff-mid+old,'orthogonal added':live-z[4],
                'outside R added':live-z[6]}
        for label,r in fields.items(): print(h,label,s.mean(r[:,0]),s.mean(r[:,1]))
        print('share of mean change due to differential term',*[s.ratio(fields['differential'][:,k],(live-old)[:,k]) for k in (0,1)])

if __name__=='__main__':
    if sys.argv[1]=='report': report(sys.argv[2])
    else: run(sys.argv[1],*map(int,sys.argv[2:]))
