"""Audit strict six and V by integrating the final Gaussian on a fresh panel."""
import ctypes as ct
import sys,time
from subprocess import run as command
from scipy.special import ndtr,ndtri
from common import *
from pack import load,write
from probe import Panel,compare
from score import ARMS,AFTER
from study import describe

TAGS = ['N32','S32','R32','C32','V32','S64','R64']


def kernel():
    CACHE.mkdir(exist_ok=True)
    out = CACHE/'strict.so'
    command(['cc','-O3','-std=c11','-ffp-contract=off','-fPIC','-shared',str(HERE/'strict.c'),'-o',str(out),'-lm'],check=True)
    fn = ct.CDLL(str(out)).probabilities
    real,integer = [np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS') for t in (np.float64,np.int32)]
    fn.argtypes = [ct.c_int,real,real,real,integer,real,real]
    fn.restype = None
    return fn


def panel(n,seed):
    p = Panel(n,seed)
    u = np.arange(n)
    bounds = np.stack([p.x[u,0,p.b],p.x[u,0,p.a]],1).copy()
    y = np.hstack([p.y[:,:,0],p.y[:,:,2]]).astype('i')
    return p,bounds,y


def exact(fn,w,ix,panel,grid=0):
    p,bounds,y = panel
    n = len(y)
    a,r,o = unpack(w)
    j,I = ix[0],ix[1:4]
    z = run(w,p.x)@r.T
    h = np.concatenate([(z+t[:,0,None,None]*a).clip(min=0) for t in (p.lo,p.hi)],1)
    b = np.ascontiguousarray(h@r.T)
    out = np.empty((n,2))
    fn(n,a,np.ascontiguousarray(o.T),b,y,bounds,out)
    wt = (a*o[:8].std(0))**2
    wt /= wt.sum()
    base = b[:,2:,I]
    delta = (h[:,:2,j:j+1]-h[:,2:,j:j+1])*r[I,j]
    end = bounds[:,0,None,None]
    def on(b0):
        cut = np.minimum(-b0/np.where(a[I]==0,1.,a[I]),end)
        pr = ndtr(cut)/ndtr(end)
        return np.where(a[I]==0,(b0>0).astype(float),np.where(a[I]>0,1-pr,pr))
    veto = ((on(base+delta)-on(base)).clip(min=0)@wt[I]).mean(1)
    assert out.min()>-1e-12 and out.max()<1.+1e-12
    if grid:
        u = (np.arange(grid)+.5)/grid
        for m in range(n):
            for col,t in enumerate((ndtri(ndtr(bounds[m,0])*u),-ndtri(ndtr(-bounds[m,1])*u))):
                count = 2 if col else 4
                logits = (b[m,:count]+t[:,None,None]*a).clip(min=0)@o.T
                q = compare(logits,np.broadcast_to(y[m,2:] if col else y[m],(grid,count))).all(1)
                assert abs(q.mean()-out[m,col])<7/grid
                if not col:
                    z = base[m]+t[:,None,None]*a[I]
                    v = (((z<=0)&(z+delta[m]>0))@wt[I]).mean()
                    assert abs(v-veto[m])<1.5/grid
    return np.column_stack([out.prod(1),veto])


def inputs():
    h = load(HERE/'pred.npz',['sites','pairs'])
    ids = h['pairs'][:,0]
    a,b = [load(HERE/(stage+'.npz'),['w'])['w'][ids] for stage in ('active','release')]
    w = np.stack([a[:,ARMS.index(s[0])] if s[1:]=='32' else b[:,AFTER.index(s[0])] for s in TAGS],1)
    return w,h['sites'][ids]


def check():
    fn = kernel()
    v = load(HERE/'calibration.npz')
    for i in range(4):
        exact(fn,v['w'][i,0],v['sites'][i],panel(5,1711072+i),4096)
    extra = panel(1024,1711071)
    t = time.process_time()
    for w,i in zip(v['w'][:24,0],v['sites']):
        exact(fn,w,i,extra)
    print('Conditional six and veto match 4096-point stratified grids on 20 prefixes; seconds per 1024', (time.process_time()-t)/24)


def collect(n):
    fn = kernel()
    w,ix = inputs()
    p = panel(n,1711070)
    rows = np.stack([[exact(fn,x,ids,p) for x in row] for ids,row in zip(ix,w)])
    write('exact',dict(data=rows.astype('f'),mass=p[0].mass),True)


def report():
    d = load(HERE/'exact.npz')
    z,p = d['data'].astype(float),d['mass']
    n,a,m,q = z.shape
    print('Conditional exact integration x10, PCG64 1711070 high starts',n,'prefixes',m,'effective n',p.sum()**2/(p@p))
    print('Mean strict six and V; vary starts AND prefix/x9 draws, common across arms')
    for k,name in enumerate(TAGS):
        print(name,*(p@z[:,k].mean(0)/p.sum()).round(7))
    tests = [('S32','R32'),('V32','R32'),('C32','S32'),('S64','R64')]
    cols = np.stack([z[:,TAGS.index(u)]-z[:,TAGS.index(v)] for u,v in tests],-1)
    delta = cols.reshape(n,m,-1)
    results = []
    draws = 20000
    rng = np.random.default_rng(1712002)
    for i in range(0,draws,500):
        u = rng.multinomial(n,np.full(n,1/n),size=500)/n
        v = rng.multinomial(m,np.full(m,1/m),size=500)*p
        v /= v.sum(1,keepdims=True)
        mean = (u@delta.reshape(n,-1)).reshape(500,m,-1)
        results.append(np.einsum('ij,ijk->ik',v,mean))
    mean = p@delta.mean(0)/p.sum()
    for key,val,s in zip([u+'−'+v+' '+k for k in ('six','V') for u,v in tests],mean,np.concatenate(results).T):
        describe(key,val,s)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect(int(sys.argv[2]))
    else:
        dict(check=check,report=report)[sys.argv[1]]()
