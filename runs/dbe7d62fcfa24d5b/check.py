"""Independent derivatives, quadrature, one-step fork and chronological replay checks."""
import argparse
from functools import cache

from experiment import *
from experiments.tiny_forecast import score as sectors


@cache
def rule(n):
    return roots_legendre(n)


def reference(w, k, n=32, m=200):
    # Direct radial and angular tensor quadrature. Integrate on x=±cos rather than orienting y.
    a, d = w[:2], w[8:]-w[6:8]
    matrix = w[2:6].reshape(2,2)
    p = np.sign(a[k])
    h = np.maximum(p*a,0)
    c = matrix@h
    knots = np.sort(np.r_[-np.pi/2,p*np.pi/4,np.arctan(-c/a),np.pi/2])
    panels = []
    for l, r in zip(knots[:-1], knots[1:]):
        if l==r:
            continue
        q = (l+r)/2
        keep = c*np.cos(q)+a*np.sin(q)>0
        if not keep[k]:
            continue
        u, v = (d*keep)@np.array([a,c]).T
        angle = np.arctan2(-v,u)
        offsets = np.r_[-5.**np.arange(6),0.,5.**np.arange(6)]/max(1.,np.hypot(u,v))
        roots = angle+np.pi*np.arange(-2,3)[:,None]+offsets
        edges = np.sort(np.r_[l,r,roots[(roots>l)&(roots<r)]])
        panels.extend(zip(edges[:-1],edges[1:]))
    if not panels:
        return np.zeros(2)
    l, r = np.array(panels).T
    q, wt = rule(n)
    t = ((r-l)[:,None]*q+(r+l)[:,None]).ravel()/2
    wgt = ((r-l)[:,None]*wt).ravel()/(4*np.pi)
    x, y = p*np.cos(t), np.sin(t)
    y2 = np.maximum(0,y[:,None]*a+np.maximum(0,x[:,None]*a)@matrix.T)
    radius, z = rule(m)
    rho = 6*(radius+1)
    mass = 6*z*rho*np.exp(-rho*rho/2)
    delta = expit((y2@d)[:,None]*rho)-(y<x)[:,None]
    grad = rho*delta*(d[k]*np.maximum(0,x*a[k])*(y2[:,k]>0))[:,None]
    return np.array([wgt@(grad@mass),wgt@((grad*grad)@mass)])


def popcheck(states):
    _, lib, table = build()
    rows = []
    err = []
    for w in states:
        for k in range(2):
            x = np.empty(2)
            lib.inspect(w,k,table,x)
            assert x[1]>=x[0]**2-1e-10
            y = reference(w,k)
            err.append(abs(reference(w,k,16,128)-y))
            rows.append(np.r_[abs(x-y),abs(x-y)/(1+abs(y))])
    print('Quadrature',len(rows),'reference low vs high abs max',np.max(err,0),
          'table vs high abs and /(1+abs true) max',np.max(rows,0))
    assert np.max(rows,0)[2:].max()<1e-5


def gradient(w, xy):
    x, y = xy
    a, d = w[:2], w[8:]-w[6:8]
    r = w[2:6].reshape(2,2)
    first = np.maximum(0,x[:,None]*a)
    h = np.maximum(0,first@r.T+y[:,None]*a)
    loss = expit(h@d)-(x>y)
    b = d*(h>0)*loss[:,None]
    gw = y[:,None]*b+(first>0)*x[:,None]*(b@r)
    read = loss[:,None]*h
    return np.column_stack([gw,(b[:,:,None]*first[:,None]).reshape(len(b),4),-read,read])


def torch_check(w, data):
    v = torch.tensor(w, requires_grad=True)
    x, y = torch.tensor(data)
    h = torch.relu(v[:2]*x[:,None])
    val = torch.relu(v[:2]*y[:,None]+h@v[2:6].reshape(2,2).T)
    loss = torch.nn.functional.cross_entropy(val@v[6:].reshape(2,2).T,(y<x).long())
    loss.backward()
    return np.max(abs(v.grad.numpy()-gradient(w,data).mean(0)))


def one_step(meta):
    state, k = meta['state'], int(meta['k'])
    w, m, v = state
    j, K = 1-k, 2+3*k
    s, xy, cuts, near, extra, z = run_trial(meta,steps=1,probe=True)
    data = xy[0]
    ga = gradient(w,data)
    g = ga.mean(0)
    angle = np.arctan2(data[1],data[0])
    keep = abs(np.angle(np.exp(1j*(angle-np.arctan2(w[k],w[k])))))<np.pi/64
    assert keep.sum()==cuts[-1]
    np.testing.assert_array_equal(data[:,keep],near[:,:cuts[-1]])
    assert np.all(abs(np.angle(np.exp(1j*(np.arctan2(extra[1],extra[0])-np.arctan2(w[k],w[k])))))<np.pi/64)
    h = gradient(w,extra).reshape(-1,16,10)
    base = ga[keep].sum(0)/BS
    lo, fresh = h.mean(1).sum(0)/BS,h[:,0].sum(0)/BS
    mean, second = reference(w,k)
    t = CUT
    rate = .04/np.sqrt(2)*t/END*.01**(2*t/2**20)
    def step(b,c):
        m1 = .9*m+.1*b
        v1 = .999*v+.001*c**2
        d = -rate*m1/(1-.9**(t+1))/(np.sqrt(v1/(1-.999**(t+1)))+1e-8)
        return np.stack([w*(1-.001*rate)+d,m1,v1]), d
    native, move = step(g,g)
    count = len(ARMS)
    errs = np.empty((count,3))
    for i,key in enumerate(ARMS):
        a, b = g.copy(), g.copy()
        ix = {'J':2+3*j,'C':3+k,'A':j}.get(key,K)
        if key in ('turn','bend'):
            tau = -(w[K]+w[3+k]*max(w[j]/w[k],0))
            arg = (np.arctan(tau)-np.pi/4)/(2 if key=='bend' else 1)
            rot = np.exp(1j*arg)*(data[0]+1j*data[1])
            a = b = gradient(w,(rot.real,rot.imag)).mean(0)
        elif key in ('M','G'):
            a[K] = mean+(key=='G')*z[0]*np.sqrt(max(0.,(second-mean**2)/BS))
        elif key not in ('N','half'):
            gain = {'R':1.,'H':np.sqrt(4.2),'F':-1.,'BH':np.sqrt(4.2),'VH':np.sqrt(4.2)}.get(key,0.)
            target = g[ix]-base[ix]+lo[ix]+gain*(fresh[ix]-lo[ix])
            if key not in ('VL','VH'):
                a[ix] = target
            if key in ('BL','BH','VL','VH'):
                b[ix] = target
        out, d = step(a,b)
        if key in ('plus','minus','norm','half'):
            out = native.copy()
            if key=='norm':
                out[0] += move*(np.linalg.norm(d)/np.linalg.norm(move)-1.)
            elif key=='half':
                out[0] = (out[0]+w)/2
            else:
                out[0,2+3*j] += (1 if key=='plus' else -1)*(d[K]-move[K])
        errs[i] = np.max(abs(out-s['endstate'][i]),1)
    assert errs[[i for i,key in enumerate(ARMS) if key not in ('M','G')]].max()<1e-11
    assert errs.max()<1.e-6
    return torch_check(w,data),errs


def main(file, n):
    z, truth = devset(file,n)
    t = time.process_time()
    checks = [one_step(elements(z,i)) for i in range(min(n,8))]
    print('Archived development',z['seed'],'torch gradient err',max(x[0] for x in checks),
          'max per-field error vs independent calculation [w,m,v]')
    error = np.max([x[1] for x in checks],0)
    print('all except M,G',np.delete(error,[5,6],0).max(0),'M,G',error[5:7])
    assert max(x[0] for x in checks)<1e-12
    with ThreadPoolExecutor(2) as pool:
        result = stack(list(pool.map(lambda i:run_trial(elements(z,i)),range(n))))
    print('CPU per suffix including checks so far',(time.process_time()-t)/n,flush=True)
    np.testing.assert_array_equal(truth,result['endstate'][:,0,0])
    assert result['error'].max()<1e-11
    last = result['endstate'][:,:,0]
    print('Exact archived N endpoints',len(last),'norm error, unmatched',result['error'].max(0))
    np.testing.assert_array_equal(sides(last),np.array([[sectors(w)[0] for w in trials] for trials in last]))
    print('Development count by variant W<=14080, W<=16384, bilateral, W precedes any mask/label mismatch up to W')
    for i,name in enumerate(ARMS):
        e = result['events'][:,i]
        print(name,(e[:,0]<=14080).sum(),(e[:,0]<=END).sum(),(result['grid'][:,-1,i]==0).sum(),
              (e[:,0]<e[:,4:].min(1)).sum() if name in ('N','L','R','H','turn','bend') else '-')
    test = np.concatenate([z['state'][:,0],last[:4].reshape(-1,10)],axis=0)
    popcheck(test)
    print('Tested dyadics vs independent sectors',last.shape[:2])
    print('Smoke replay digest',digest(*result.values()))
    return z, result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('file',type=Path)
    parser.add_argument('n',type=int)
    args = parser.parse_args()
    main(args.file,args.n)
