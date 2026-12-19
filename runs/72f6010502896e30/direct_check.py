"""Check conditional losses against ten explicit network steps at independent Gaussian strata."""
from time import process_time
import sys
from scipy.special import ndtr,ndtri
import closure
from acquire import metrics
from rate import inputs
from study import *
from observe import repeat
from sweep import sweep

ROWS=4096
STEPS=32
NAMES=('sweep','three','frozen','once','stagger','wide')

def test(g,dev):
    start=process_time()
    w,a=inputs(g,dev)
    records=[]
    genroot=2400520 if dev else 2417000
    for i,v in enumerate(w[:4]):
        grid=closure.geometry(8)
        n=a['sweep'][i,8,1]
        _,sign,profiles=metrics(v,8,grid,n)
        assert sign==a['profile'][i,-1]
        ix=rng(genroot,g,i).choice(n,ROWS,replace=False)
        r=grid[ix].astype(float)
        ids=r[:,10:13].astype(np.int32)
        row=np.arange(ROWS)
        k=ids[:,2]
        bounds=r[row[:,None],ids[:,[2,1,0]]]
        sf=ndtr(-np.column_stack([bounds,r[:,13]]))
        assert (np.diff(sf)<0).all()
        raw=np.empty((2,ROWS,3),np.uint8)
        x=r[:,:10].T.copy()
        for h in range(2):
            stream=rng(genroot+1,g,i,h)
            for j in range(3):
                v0=sf[:,j];v1=sf[:,j+1]
                z=(np.arange(STEPS)[:,None]+stream.uniform(size=(STEPS,ROWS)))/STEPS
                t=-ndtri(v0+z*(v1-v0))
                b=np.broadcast_to(x[:,None,:],(10,*t.shape)).copy()
                b[k,:,row]=t.T
                hits=np.empty(STEPS*ROWS,np.int32)
                repeat(len(hits),v.ctypes.data,b.ctypes.data,hits.ctypes.data)
                raw[h,:,j]=hits.reshape(t.shape).sum(0)
        predicted=np.stack([p[ix] for p in profiles]+[sweep(unpack(v),r[:,:10],ids,4.5)[:,:3]])
        mass=(r[:,15:18]*r[:,18:21]).sum(1)
        truth=raw*r[None,:,18:21]/STEPS
        delta=predicted[:,None]-truth[None]
        d=(delta*r[:,15:18]).sum(3)/mass
        bias=d.mean(1)@mass/mass.sum()
        risk=d.prod(1)@mass/mass.sum()
        error=(delta.prod(1)*(r[:,15:18]/r[:,18:21])).sum((1,2))/mass.sum()
        records.append((ix,raw,np.column_stack([bias,risk,error])))
    data=dict(zip(('index','hits','loss'),map(np.stack,zip(*records))))
    save(OUT/f'direct{g}.npz',**data)
    print('direct',g,len(records),digest(**data),round(process_time()-start,2),flush=True)

def summarize(dev):
    from report import write
    loss=[]
    for g in GROUPS:
        key=(0 if g<12 else 12 if g<15 else 15) if dev else g
        loss.append(load(OUT/f'direct{key}.npz')['loss'])
    rows=[]
    for label,G in [(str(g),[g]) for g in GROUPS]+[('bases.002',range(0,12,2)),('bases.004',range(1,12,2))]:
        values=np.stack([loss[g] for g in G])
        mean=values.mean((0,1))
        se=np.sqrt(values.var(1,ddof=1).mean(0)/(values.shape[0]*values.shape[1]))
        for j,m in enumerate(NAMES):rows.append((label,m,*mean[j],*se[j]))
    write(OUT/'direct.tsv',('group','method','bias','line','cell','se_bias','se_line','se_cell'),rows)

if __name__=='__main__':
    if sys.argv[1]=='summary':summarize('dev' in sys.argv)
    else:
        for g in map(int,sys.argv[2:]):test(g,sys.argv[1]=='dev')
