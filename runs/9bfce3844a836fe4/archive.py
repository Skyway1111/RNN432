"""Pack raw arrays. Recompute signed winner sets without thresholding tiny values."""
from study import *
from experiments.tiny_sectors import sectors

KINDS = ['main','alt','ordinary','low','high','bilateral']


def arms_for(kind):
    return NAMES if kind=='main' else ALT if kind=='alt' else CONTROLS


def load(kind):
    return dict(np.load(HERE/(kind+'.npz')))


def pack(kinds):
    z=dict(np.load(TMP/'panel.npz'))
    if 'main' in kinds:
        np.savez_compressed(HERE/'prefix.npz',**z)
        print('prefix',len(z['seed']),digest(*z.values()))
    for kind in kinds:
        paths=sorted(TMP.glob(f'{kind}-[0-9]*.npz'))
        if not paths:
            continue
        m=merge(paths)
        n=len(m['seed'])
        np.testing.assert_array_equal(m['seed'],cohort(z,kind)['seed'][:n])
        np.testing.assert_array_equal(m['snaps'][:,-1],m['warm'][:,:,0])
        assert all(np.isfinite(a).all() for a in m.values())
        np.savez_compressed(HERE/(kind+'.npz'),**m)
        print(kind,n,'SHA256',digest(*m.values()),flush=True)


def compare(edges, z, ref):
    left=np.r_[0,edges[:-1]]
    center=(edges+left)/2
    mass=edges-left
    y=np.searchsorted(z[0],center).clip(0,len(z[0])-1)
    h=np.searchsorted(ref[0],center).clip(0,len(ref[0])-1)
    a,b=z[1][y],ref[1][h]
    assert mass[z[2][y]!=ref[2][h]].sum()<1e-12
    changed=(a>0)!=(b>0)
    better=changed&((a>0)==z[2][y])
    return mass@changed,mass@better,mass@(a!=b)


def geometry(w):
    """Cumulative mass order agrees because x half-plane and y cut order are fixed."""
    rows=list(sectors(tiny.unpack(w)))
    values={s for m,s,y in rows if s}
    signed=int(-1 in values)-int(1 in values) if values else 2
    assert signed==support(w)
    mass,s,label=map(np.array,zip(*rows))
    assert max(abs(mass[label>0].sum()-.5),abs(mass[label==0].sum()-.5))<1e-12
    bounds=np.cumsum(mass)
    bounds[-1]=1
    info=[signed,mass@(s==0),mass@((s>0)==label),mass@((s<0)&(label==0)),mass@((s>0)&(label==1))]
    return (bounds,s,label),info


def outcomes(w, names):
    all_rows=[geometry(a) for a in w]
    endpoints=[r[0] for r in all_rows]
    labels=np.array([r[1] for r in all_rows])
    differences=[]
    for base in ('N','S'):
        reference=endpoints[names.index(base)]
        out=[compare(np.union1d(x[0],reference[0]),x,reference) for x in endpoints]
        d=np.array(out)
        np.testing.assert_allclose(2*d[:,1]-d[:,0],labels[:,2]-labels[names.index(base),2],atol=2e-12)
        differences.append(d)
    return np.column_stack([labels,*differences])


def score(z,kind):
    names=arms_for(kind)
    restored=names+SWAPS if kind=='main' else names
    warm=np.stack([outcomes(w,names) for w in z['warm'][:,:,0]])
    late=np.stack([outcomes(w,restored) for w in z['late'][:,-1]])
    ys=sides(z['snaps'])
    yl=sides(z['late'])
    np.testing.assert_array_equal(ys[:,-1],warm[:,:,0])
    np.testing.assert_array_equal(yl[:,-1],late[:,:,0])
    return dict(warm=warm,late=late,ys=ys,yl=yl)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pack','score'])
    parser.add_argument('kinds',nargs='*')
    args=parser.parse_args()
    kinds=args.kinds or KINDS
    if args.stage=='pack':
        pack(kinds)
    else:
        for kind in kinds:
            if (HERE/(kind+'.npz')).exists():
                s=score(load(kind),kind)
                np.savez_compressed(TMP/(kind+'-scores.npz'),**s)
                print('rational endpoints',kind,s['warm'].shape[0]*(s['warm'].shape[1]+s['late'].shape[1]),
                      'vs exact dyadic checks, choices and accuracy consistent',digest(*s.values()),flush=True)
