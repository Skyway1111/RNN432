"""One bias per learner in the fixed .05 RMS box. Finite-sample ceiling by dual conflicts."""
from io import BytesIO
import sys
from time import process_time

import numpy as np

from data import HERE,ROOT,Network,draw,models
from exact import Case,at_precision,dyadic,static_coeffs
from run import save
from solve import Hull


def read_one(fp,d=16):
    tag = fp.read(1)[0]
    if tag == 0:
        return np.zeros(d)
    if tag == 1:
        return np.frombuffer(fp.read(d*8),dtype='<f8')
    if tag == 2:
        fp.read(1)
        read_one(fp)
        read_one(fp)
    elif tag > 3:
        fp.read(9*(tag-3))
    return None


def witnesses(data):
    fp = BytesIO(data)
    return [[read_one(fp) for j in range(4)] for i in range(64)]


def dual(z,r,coef):
    """Search 72 inequalities jointly with one physical t_i per gate."""
    knots = np.sort(np.concatenate([-r[None],np.clip(-z,-r,r),r[None]]),axis=0)
    keep = np.vstack([np.ones_like(r,dtype=bool),np.diff(knots,axis=0)>0])
    i,k = np.nonzero(keep.T)
    h = np.maximum(z[:,i].T+knots[k,i,None],0.)
    value = (coef[:,i].T.reshape(len(i),8,9)*h[:,:,None]).reshape(len(i),72)
    sol = Hull(value.T/max(abs(value).max(),1.e-12),i,len(r)).get()
    if sol is None or sol[0] > 1.e-8:
        return None
    y = sol[2]
    pos = np.flatnonzero(y>1.e-11)
    if len(pos):
        return pos,y[pos]


def conflict(a,b,rad,ind,y):
    """Exact support on the common input scale. Each pair has eight knots per gate."""
    E = max(a.E,b.E)
    limits = at_precision(rad,E)
    coefs = [[0]*a.d for _ in range(8)]
    weights,_ = dyadic(y)
    assert min(weights)>=0 and sum(weights)>0 and a.o == b.o
    for q,j in zip(weights,ind):
        case = a if j<36 else b
        i = j%36
        row = coefs[j//9]
        p = case.o[case.opp[i]]
        n = case.o[case.rivals[i]]
        for k in range(a.d):
            row[k] += q*(p[k]-n[k])
    total = 0
    for k,(r,c) in enumerate(zip(limits,zip(*coefs))):
        z = [u<<(E-t.E) for t in (a,b) for u in t.z[k]]
        cuts = [-r,r,*[-v for v in z if -r < v < r]]
        total += max(sum(u*max(v+x,0) for u,v in zip(c,z)) for x in cuts)
    return total <= 0


def clique_cover(ok,adj):
    """Color the complement by saturation and check the complete disjoint cover."""
    groups = []
    remaining = set(np.flatnonzero(ok).tolist())
    degrees = adj[:,ok].sum(1)
    while remaining:
        def score(i):
            return sum(any(not adj[i,j] for j in group) for group in groups),-int(degrees[i]),-i
        k = max(remaining,key=score)
        remaining.remove(k)
        for group in groups:
            if all(adj[k,j] for j in group):
                group.append(k)
                break
        else:
            groups.append([k])
    assert sorted(j for g in groups for j in g) == np.flatnonzero(ok).tolist()
    assert all(adj[i,j] for g in groups for i in g for j in g if i != j)
    return len(groups)


def upper(ok,native,gains,adj):
    new = gains&ok
    preserve = new&~adj[:,native].any(1)
    return [int(ok.sum()),clique_cover(ok,adj),int(new.sum()),clique_cover(new,adj),
            int(preserve.sum()),clique_cover(preserve,adj)]


def sample(i,w,r,fraction,net,feasible,raw,verify=None):
    p,x,y,meta = draw(ROOT+i,64)
    z,_ = net.prepare((p,x,y,meta))
    all_w = witnesses(raw)
    rows = np.flatnonzero(feasible)
    possible = np.array([all_w[j][3] is not None for j in range(64)])
    assert np.array_equal(possible,feasible)
    f = np.stack([all_w[j][3] for j in rows]+[np.zeros(16),fraction,-fraction])
    scores = net.live(z[None,:,:,:],(f*r)[:,None,None,:])
    hits = np.take_along_axis(scores,y[None,:,:,None],axis=-1)
    np.put_along_axis(scores,y[None,:,:,None],-np.inf,axis=-1)
    cover = (hits[...,0] > scores.max(3)).all(2)
    assert np.all(cover[np.arange(len(rows)),rows])
    skip = cover.T@cover
    coeff = static_coeffs(w)
    cases = {j:Case(coeff,p[j,0],x[j],y[j]) for j in rows}
    C = {j:net.O[t.opp]-net.O[t.rivals] for j,t in cases.items()}
    edges = np.zeros((64,64),bool)
    records = []
    tested = 0
    if verify is not None:
        for a,b,idx,alpha in verify:
            assert a != b and conflict(cases[a],cases[b],r,idx,alpha)
            edges[a,b]=edges[b,a]=True
    else:
        for a,b in zip(*np.where(np.triu(feasible[:,None]&feasible[None,:]&~skip,1))):
            tested += 1
            proof = dual(np.concatenate([z[a],z[b]]),r,np.concatenate([C[a],C[b]]))
            if proof and conflict(cases[a],cases[b],r,*proof):
                edges[a,b]=edges[b,a]=True
                records.append((i,a,b,*proof))
    assert not (skip&edges).any()
    # A simultaneous lower witness on this same finite sample, selected with hindsight.
    best = np.argmax(cover.sum(1))
    winners = np.flatnonzero(cover[best])
    assert all(cases[j].direct(cases[j].radius(r),f[best])>0 for j in winners)
    return edges,records,len(winners),tested


def rep(out):
    print('exactly certified incompatible pairs',out[:,6].sum())
    print('sums [oracle, cover, G oracle, G cover, G possibly preserve W, corresponding cover, edges, hindsight fixed, G, native]')
    print(out.sum(0))
    print('finite panel fraction: native, hindsight fixed lower, fixed upper, per-case',
          out[:,[9,7,1,0]].mean(0)/64)
    print('G shares: per-case, fixed upper, fixed upper preserving all W',
          out[:,[2,3,5]].sum(0)/out[:,8].sum())


def run(n,check=False):
    start = process_time()
    seeds,ws = models()
    with np.load(HERE/'main.npz') as a:
        stats,sign = a['stats'],a['counts'][:,:,:,0]
        box,bias,proofs,cuts = a['box'],a['bias'],a['proofs'],a['cuts']
    assert not (sign[:,:,3]==0).any()
    if check:
        with np.load(HERE/'graph.npz') as data:
            edges,ind,alpha,offset = data['edges'],data['ind'],data['alpha'],data['offset']
            ref = data['stats']
        stored = [[] for _ in range(n)]
        for j,(k,a,b) in enumerate(edges):
            sl = slice(offset[j],offset[j+1])
            stored[k].append((a,b,ind[sl].astype(int),alpha[sl]))
    allrows,records = [],[]
    tested = 0
    for i,w in enumerate(ws[:n,0]):
        b = box[i]
        net = Network(w)
        fr = np.divide(bias[i],b,out=np.zeros_like(b),where=b>0)
        ok = sign[i,:,3]>0
        native = stats[i,:,0,0]
        gains = ~native&stats[i,:,-1,0]
        stream = proofs[cuts[i]:cuts[i+1]].tobytes()
        adj,rec,best,k = sample(i,w,b,fr,net,ok,stream,stored[i] if check else None)
        bound = upper(ok,native,gains,adj)
        assert native.sum() <= best <= bound[1] <= bound[0]
        allrows.append([*bound,adj.sum()//2,best,gains.sum(),native.sum()])
        records.extend(rec)
        tested += k
        if i%32 == 31 or i == n-1:
            print('through',i,'LP tested',tested,'edges',len(records),'CPU',round(process_time()-start,2),flush=True)
    out = np.array(allrows)
    rep(out)
    if check:
        np.testing.assert_array_equal(out,ref)
        print('all edges, covers and hindsight witnesses independently verified')
    elif n == len(ws):
        save(HERE/'graph.npz',stats=out,edges=np.array([v[:3] for v in records],np.int32),
             offset=np.r_[0,np.cumsum([len(v[3]) for v in records])],
             ind=np.concatenate([v[3] for v in records]).astype(np.uint8),
             alpha=np.concatenate([v[4] for v in records]))


if __name__ == '__main__':
    if 'report' in sys.argv:
        rep(np.load(HERE/'graph.npz')['stats'])
    else:
        run(3 if 'quick' in sys.argv else 304,'verify' in sys.argv)
