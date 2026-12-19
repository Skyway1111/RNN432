"""Independent NumPy decision replay. Infer all labels from complete inputs, including quartets."""
import sys
from scipy.special import ndtr,ndtri,logsumexp
from spec import *


def sample(d,i,repeat):
    n = NS[d]
    seed = 5133500+i+(400 if n==3 else 0)+800*repeat
    count = 8192 if repeat else 2048
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((count,n-1))
    row = np.arange(count)
    b,a = x.argsort(1)[:,-2:].T
    m,s = ndtr(x[row,a]),ndtr(x[row,b])
    swap = x.copy()
    swap[row,a],swap[row,b] = x[row,b],x[row,a]
    lo = ndtri(s*rng.random(count))
    rng.random(count)
    rng.integers(1,size=count)
    hi = ndtri(m+(1-m)*rng.random(count))
    quart = np.column_stack((np.vstack((x,x,swap,swap)),np.tile(np.concatenate((hi,lo)),2)))
    y = quart.argsort(1)[:,-2]
    np.testing.assert_array_equal(y.reshape(4,-1),np.stack((a,b,b,a)))
    iid = np.random.default_rng(seed+1600).standard_normal((count*4,n))
    return quart,y,np.minimum(1-m,s),iid,iid.argsort(1)[:,-2]


def forward(v,x,d,arm):
    n = x.shape[-1]
    a = v[:d]
    earlier = v[d:d+d*d].reshape(d,d)
    output = v[d+d*d:-d*d].reshape(n,d)
    last = v[-d*d:].reshape(d,d)
    h = np.zeros((len(x),d))
    for j,z in enumerate(x.T):
        r = last if j==n-1-(arm=='D') else earlier
        h = np.maximum(h@r.T+np.outer(z,a),0.)
    return h@output.T


def decision(v,d,arm,panel):
    x,y,mass,iid,target = panel
    z = forward(v,x,d,arm)
    row = np.arange(len(y))
    want = z[row,y].copy()
    pair = want>z[row,np.roll(y,len(y)//2)]
    z[row,y] = -np.inf
    joint = want>z.max(1)
    def weighted(u):
        return np.average(u.reshape(4,-1).all(0),weights=mass)
    f = forward(v,iid,d,arm)
    p = f.argmax(1)
    loss = (logsumexp(f,axis=1)-f[np.arange(len(iid)),target]).mean()
    return np.array((weighted(joint),weighted(pair),(p==target).mean(),loss)),p


def forecast(early,models,d,panel):
    x,y = panel[-2:]
    zz = [forward(w,x,d,'J') for w in models]
    ordinary = zz[0].argmax(1)
    truth = forward(early,x,d,'J').argmax(1)
    real = (ordinary!=y)&(truth!=y)&(truth!=ordinary)
    out = []
    row = np.arange(len(y))
    for v in zz:
        pred = v.argmax(1)
        wrong = (ordinary!=y)&(pred!=y)&(pred!=ordinary)
        delta = v-zz[0]
        diff = (delta[row,truth]-delta[row,ordinary])[real]
        out.append([np.sum(wrong),np.sum(real&(pred==truth)),np.sum(real),
                    np.sum(diff>0)+.5*np.sum(diff==0)])
    return np.asarray(out)


def audit(d,num,repeat):
    archive = data(HERE/f'{tag(d)}.npz')
    totals,repeat_rows = [],[]
    for i in range(num):
        panel = sample(d,i,repeat)
        end = archive['end'][i]
        if repeat:
            rows = [decision(end[k],d,ARMS[k],panel)[0] for k in (0,1,2)]
            repeat_rows.append(rows)
            continue
        metrics,decisions = zip(*(decision(end[ARMS.index(s)],d,s,panel) for s in ('N','U','M','H','D','A','B','J')))
        ref = archive['obs'][i,1,GRID.index(4096),[ARMS.index(s) for s in ('N','U','M','H','D','A','B','J')]]
        np.testing.assert_allclose(metrics,ref[:,[0,1,4,5]],atol=1e-12,rtol=1e-12)
        wrong = np.mean((decisions[0]!=decisions[2])&(decisions[0]!=panel[-1])&(decisions[2]!=panel[-1]))
        assert ref[2,9]==wrong
        f = forecast(archive['early'][i],archive['pred'][i],d,panel)
        expected = archive['predicted'][i,1,GRID.index(32)][:,[1,3,9,8]]
        np.testing.assert_array_equal(f,expected)
        totals.append((metrics[2][0]-metrics[0][0],metrics[2][2]-metrics[0][2],wrong))
    if repeat:
        z = np.asarray(repeat_rows)
        print('repeat N/U/M R pair acc CE',tag(d),num,z.mean(0))
        if num==COUNT:
            save(HERE/f'repeat{tag(d)}.npz',scores=z)
    else:
        print('recount all witnesses and forecast wrong counts exact',tag(d),num,
              'M−N R, accuracy, changed wrong',np.mean(totals,0))


if __name__=='__main__':
    d,count = map(int,sys.argv[1:3])
    for repeat in map(int,sys.argv[3:]):
        audit(d,count,repeat)
