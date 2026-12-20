"""Keep exact per-start decision counts and replay hashes. Full trajectories regenerate locally."""
from hashlib import sha256
import numpy as np
from spec import *
from score import METRICS,QM

BASIC = ('Y','q_gain','q_loss','acc','H','I','L','change','wrong','shareH','shareI','shareL')
PRIMARY = BASIC+('pair','high','low','D_only','T_only','pair_fix','out_fix','last_fix','p_fail',
                'out_fail','last_fail','rescue_Dpos','loss_Dpos','gain','loss','toLast','fromLast',
                'wrong_max','wrong_third','wrong_other','loss_max','loss_third','loss_other')
PRIMARY_FLOAT = ('near_dD','near_dT','near_dM','ce')
AGES_REP = [(age,r) for age in AGES for r in range(2)]
SECOND_REP = [(65536,0),(65536,1),(16384,0)]
CROSS_REP = SECOND_REP

def sample(path,*names):
    with np.load(path) as f:
        return tuple(f[key] for key in names)

def collect(kind,age,rep,name):
    return np.concatenate([sample(file(kind,j,age,rep),name)[0] for j in range(COUNT//GROUP)])

def select(x,labels):
    return x[...,[METRICS.index(k) for k in labels]]

def length(v,k):
    if k in 'HIL' and len(k)==1:
        return v[...,METRICS.index('share'+k)]*NI
    return NQ if k in QM else NI

def encode(x,labels):
    rows = [x[...,METRICS.index(k)]*length(x,k) for k in labels]
    counts = np.stack(rows,axis=-1)
    np.testing.assert_allclose(counts,counts.round(),atol=1e-9,rtol=0)
    assert counts.min()>=0 and counts.max()<=NI
    return counts.round().astype(np.uint16)

def decode(a,labels=BASIC):
    # Missing channels are NaN. Recover conditional denominators before rates.
    x = np.full((*a.shape[:-1],len(METRICS)),np.nan)
    for key in (k for k in labels if k.startswith('share')):
        x[...,METRICS.index(key)] = a[...,labels.index(key)]/NI
    for j,k in enumerate(labels):
        x[...,METRICS.index(k)] = a[...,j]/length(x,k)
    return x

def prefix(kind,age,rep):
    return f'{kind}_{age}_{rep}'

def pack():
    out = {}
    def save_counts(kind,age,r,x,names=BASIC):
        y = encode(x,names)
        np.testing.assert_allclose(select(decode(y,names),names),select(x,names),atol=5e-15,rtol=0)
        out[prefix(kind,age,r)] = y
    for age,r in AGES_REP:
        x = collect('test',age,r,'scores')
        save_counts('main',age,r,x,PRIMARY)
        out[prefix('mainflt',age,r)] = select(x,PRIMARY_FLOAT)
        out[prefix('work',age,r)] = collect('live',age,r,'work')[:,GRID.index(512)]
        if r==0:
            d = {k:collect('design',age,0,k) for k in ['delta','fit','stats','g','cov']}
            out[f'fit_{age}'] = d['fit']
            out[f'stats_{age}'] = d['stats']
            out[f'norms_{age}'] = np.linalg.norm(d['delta'],axis=-1)
            out[f'pressure_{age}'] = d['g'].reshape(COUNT,3,160)@d['delta'].transpose(0,2,1)
            z = d['delta'].reshape(COUNT,-1,10,16)
            out[f'energy_{age}'] = np.sqrt(((z@d['cov'][:,None])*z).sum((-1,-2))/10)
    for age,r in CROSS_REP:
        save_counts('cross',age,r,collect('cross',age,r,'metrics'))
    for age,r in SECOND_REP:
        x = collect('graded',age,r,'scores')
        save_counts('second',age,r,x)
        out[prefix('secondce',age,r)] = x[...,METRICS.index('ce')]
        out[prefix('diag',age,r)] = collect('feedback',age,r,'diag')
        if not r:
            out[f'newfit_{age}'] = collect('newfit',age,0,'fit')
    for r in (0,1):
        save_counts('renew',0,r,collect('retimed',0,r,'scores'))
    for k in ('first','second','cos','matches','overlap'):
        out['prop_'+k] = collect('proposals',0,0,k)
    for k in ('test','diagnostic','fit'):
        out['redirect_'+k] = collect('redirect',0,0,k)
    for k,v in out.items():
        assert np.isfinite(v).all(),k
    return out

def hashes():
    rows = []
    for p in sorted(CACHE.glob('*.npz')):
        if p.name.startswith(('dev','rdev')):
            continue
        with p.open('rb') as f:
            h = sha256()
            while chunk:=f.read(2**20):
                h.update(chunk)
        rows.append(f'{h.hexdigest()}  {p.name}')
    return '\n'.join(rows)+'\n'

if __name__=='__main__':
    path = HERE/'counts.npz'
    digestfile = HERE/'replay.sha256'
    packed = pack()
    if path.exists():
        with np.load(path) as f:
            assert set(packed)==set(f.files)
            for k,v in packed.items():
                np.testing.assert_array_equal(v,f[k])
        assert hashes()==digestfile.read_text()
        print('replay exact',len(packed),'tables')
    else:
        np.savez_compressed(path,**packed)
        digestfile.write_text(hashes())
    print('counts bytes',path.stat().st_size,'cache files',len(digestfile.read_text().splitlines()))
