"""Immediate gate response to removing, doubling or exchanging specific messages."""
from common import *
from force import design
from scipy.special import ndtr
from pack import write,load
from study import Draw
import sys,time

X,INC = design(2048,1711050)
M = np.maximum.accumulate(np.column_stack((np.zeros(len(X)),X[:,:8])),1)
REC = INC>0
SMALL = REC&(ndtr(-X[:,:9])>=.5*ndtr(-M))
SIGN = 2.*SMALL-REC
KEYS = ['intact','removed','doubled','alt_removed','exchanged','empirical','active_gap','coactive_record','n_record','none']
WAVE = ['cut','N32','X32']


def metrics(w,ix):
    a,r,o = unpack(w)
    j,k = ix[0],ix[4]
    i = ix[[1,2,3,5,6,7]]
    h = run(w,X,True)[:,:9]
    active = h[:,:,j]>0
    n = (active&REC).sum()
    v = h@r[i].T
    unit = abs(a[i]).clip(min=1.e-30)
    d = h[:,:,j:j+1]*r[i,j]
    other = h[:,:,k:k+1]*r[i,k]
    signed = (SIGN*active)/max(n,1)
    def gap(q):
        return np.einsum('nt,nti->i',signed,q).reshape(2,3).mean(1)
    def calc(b):
        p = ndtr(b/unit)
        zero = a[i]==0
        if zero.any():
            p[...,zero] = b[...,zero]>0
        return p
    prob = calc(v)
    def opened(anyq):
        return gap(calc(anyq))
    empirical = v+X[:,1:,None]*a[i]>0
    co = np.einsum('nt,nti->i',active&REC,prob).reshape(2,3).mean(1)/max(n,1)
    ans = [gap(prob),opened(v-d),opened(v+d),opened(v-other),opened(v-d+d[np.arange(len(X))^1]),
           gap(empirical),np.full(2,signed.sum()),co,np.full(2,n/len(X)),np.full(2,float(n==0))]
    return np.array(ans).T


def check():
    from risk import change
    rng = np.random.default_rng(1711051)
    c = load(HERE/'calibration.npz')
    now = time.process_time()
    for w,ix in zip(c['state'][:12,0],c['sites']):
        p = rng.permutation(16)
        s = 2.**rng.uniform(-4,4,16)
        obs = metrics(w,ix)
        np.testing.assert_allclose(obs,metrics(change(w,s,p),np.argsort(p)[ix]),atol=1e-12)
        assert obs.shape==(2,len(KEYS)) and np.max(abs(obs[:,:7]))<=1+1.e-10
    print('Exact gauge and permutation checks on 12 paired archive probes, CPU',time.process_time()-now)


def inputs():
    cuts = load(HERE/'prefix.npz',['w'])['w'][:,0]
    trained = load(HERE/'active.npz',['w'])['w'][:,0]
    repeat = load(HERE/'release.npz',['repeat32'])['repeat32']
    return np.stack([cuts,trained,repeat],1),load(HERE/'pred.npz',['sites'])['sites']


def collect():
    w,ix = inputs()
    data = np.stack([[metrics(t,loc) for t in row] for row,loc in zip(w,ix)])
    print('Mean small minus large open mass normalized by number of active records')
    write('aperture',dict(data=data),True)


def report():
    ids = load(HERE/'pred.npz',['pairs'])['pairs']
    data = load(HERE/'aperture.npz')['data']
    print('Order per row: small−large open mass divided by all records with active j, coactivity, records per history, fraction none.')
    print(*KEYS)
    for part,which in [('all',np.arange(len(data))),('high',ids[:,0]),('matched',ids[:,1])]:
        b = Draw(len(which))
        for t,timepoint in enumerate(WAVE):
            x = data[which,t]
            print(timepoint,part,len(x))
            print('selected',*x[:,0].mean(0).round(7))
            print('next',*x[:,1].mean(0).round(7))
            v = x[:,:,0]-x[:,:,1]
            b.rows({'selected−removed':v[:,0], 'selected−removed vs next':v[:,0]-v[:,1],
                    'removed alt−selected':x[:,0,3]-x[:,0,1], 'selected−exchanged':x[:,0,0]-x[:,0,4],
                    'doubled−selected':x[:,0,2]-x[:,0,0], 'empirical−analytic':x[:,0,5]-x[:,0,0]})


if __name__=='__main__':
    dict(check=check,collect=collect,report=report)[sys.argv[1]]()
