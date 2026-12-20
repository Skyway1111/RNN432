"""Pre-specified worst and best assignments of every unresolved case."""
import sys
import numpy as np
from data import HERE, ROOT, rng
from run import STATS, LOG, DETAIL, METHODS

NAMES = ['G reachable W/8', 'G reachable W', 'W minus score K>T', 'W minus shared scalar',
         'M minus W', 'W_RMS minus fixed bias', 'fixed bias minus native']
CUT = np.array([.5,.5,.15,.15,.05,.10,.005])
DIRECTION = np.array([-1.,1.,1.,1.,1.,1.,1.])


def get(mode):
    with np.load(HERE/(mode+'.npz')) as a:
        s = {k:a['stats'][...,i] for i,k in enumerate(STATS)}
        t = {k:a['details'][...,i] for i,k in enumerate(DETAIL)}
        c = {k:a['counts'][...,i] for i,k in enumerate(LOG)}
        return a['specs'].tolist(),s,t,c,a['diag'],a['fit'],a['seeds']


def endpoints(s,c):
    w,f = s['before'][:,:,0],s['before'][:,:,-1]
    g = ~w&f
    lo,hi = 1.*(c['sign']>0),1.*(c['sign']>=0)
    lower,upper = [],[]
    for x,y,z in [(lo,hi,lower),(hi,lo,upper)]:
        z.extend([g*x[:,:,0],g*x[:,:,1],x[:,:,1]-s['Tfixed'][:,:,1],
                  x[:,:,1]-s['shared'][:,:,1],x[:,:,4]-y[:,:,1],
                  x[:,:,3]-s['learned'][:,:,3],1.*s['learned'][:,:,3]-w])
    return np.stack([g,*lower,*upper],axis=-1).mean(1)


def convert(a):
    assert (a[...,0]>0).all()
    ans = a[...,1:].copy().reshape(*a.shape[:-1],2,7)
    ans[...,:,:2] /= a[...,0,None,None]
    return ans


def weights(g,n):
    return g.multinomial(n,np.full(n,1./n),size=20000)


def interval(x):
    g = rng(ROOT+9000)
    a = np.concatenate([weights(g,176),weights(g,128)],axis=1)/304
    estimate,b = convert(x.mean(0)),convert(a@x)
    sd = b.std(0,ddof=1)
    dev = np.abs(b-estimate)/np.where(sd>0,sd,1.)
    q = np.quantile(dev.max((1,2)),.95)
    lo,hi = estimate[0]-q*sd[0],estimate[1]+q*sd[1]
    print('20k stratified paired bootstrap maximum over 7x2 endpoints, simultaneous 95%, q',q)
    print('endpoint, op, bound, identified [low high], band [low high], status')
    for i,name in enumerate(NAMES):
        a,b = (lo[i],hi[i]) if DIRECTION[i]==1 else (-hi[i],-lo[i])
        threshold = DIRECTION[i]*CUT[i]
        verdict = 'support' if a>threshold else ('refute' if b<threshold else 'unresolved')
        print(name,'>' if DIRECTION[i]==1 else '<',CUT[i],estimate[:,i],np.array([lo[i],hi[i]]),verdict)
    for name,rows in [('A',x[:176]),('B',x[176:])]:
        print('cohort',name,'bounds by endpoint',convert(rows.mean(0)))


def common(mode):
    specs,s,t,c,diag,fit,seeds = get(mode)
    print('\n------------',mode,len(seeds),'learners',len(s['before'][0]),'cases each; specs',specs)
    print('accepted, offered, empirical acceptance, mean H,L conditional quantiles',
          diag[:,0].sum(),diag[:,1].sum(),diag[:,0].sum()/diag[:,1].sum(),diag[:,2:].mean(0))
    print('native, pair before, D positive, K positive, fixed T with bounded K, fixed T with free K,')
    print('actual nearest max-D, shared scalar, reachable low/high, absolute native success lost by max-D')
    keys = 'before pair D K Tfixed scorefree maxD shared'.split()
    for i,spec in enumerate(specs):
        vals = [s[k][:,:,i].mean() for k in keys]
        loss = np.mean(s['before'][:,:,i]&~s['maxD'][:,:,i])
        print(spec,np.array([*vals,(c['sign'][:,:,i]>0).mean(),(c['sign'][:,:,i]>=0).mean(),loss]))
    print('counts by spec (+,−,unknown), tiny 0<|certificate|/Q<1e-8, zero certificate, minimum abs nonzero/Q')
    for j,spec in enumerate(specs):
        sign = c['sign'][:,:,j]
        a = np.abs(t['cert'][:,:,j])/t['scale'][:,:,j]
        v = a[(sign!=0)&(a>0)]
        print(spec,*[int((sign==k).sum()) for k in [1,-1,0]],
              int((v<1.e-8).sum()),int(((a==0)&(sign!=0)).sum()),v.min(initial=np.inf))
        if np.any(sign==0):
            print('unknown [model,zero-based quartet]',[(int(seeds[k]),int(h)) for k,h in np.argwhere(sign==0)][:100])
    print('methods',METHODS)
    print(np.array([np.bincount(m.ravel(),minlength=len(METHODS)) for m in c['method'].transpose(2,0,1)]))
    print('total nodes, max, failures, branches, upper leaves')
    print(np.stack([c['nodes'].sum((0,1)),c['nodes'].max((0,1)),*[c[k].sum((0,1)) for k in ('failures','branches','leaves')]],1))
    if mode != 'tiny':
        Y,F = s['before'][:,:,0],s['before'][:,:,-1]
        G = ~Y&F
        print('W,F rates, G count, W-only count, net gain',Y.mean(),F.mean(),G.sum(),(Y&~F).sum(),F.mean()-Y.mean())
        print('By spec among G: fixed T bounded, shared, full low/high. Net gain ratios unconditional, fixed T and oracle')
        for j,spec in enumerate(specs):
            if spec in ('M','F'):
                continue
            x = c['sign'][:,:,j]
            print(spec,np.array([s['Tfixed'][:,:,j][G].mean(),s['shared'][:,:,j][G].mean(),
                                 (x[G]>0).mean(),(x[G]>=0).mean(),
                                 (s['Tfixed'][:,:,j].mean()-Y.mean())/(F.mean()-Y.mean()),
                                 ((x>0).mean()-Y.mean())/(F.mean()-Y.mean())]))
        for cohort,b in [('A',slice(0,176)),('B',slice(176,None))]:
            if not G[b].any():
                continue
            print('cohort',cohort,'G n',G[b].sum(),'reachable among G by dose', (c['sign'][b][G[b]]>0).mean(0))
    if mode == 'main':
        print('RMS bias: fitted multiples/counts',np.unique(fit[:,1],return_counts=True))
        print('main native, fixed, reversed',*[s[k][:,:,3].mean() for k in ['before','learned','sham']])
        interval(endpoints(s,c))
    print('among constructive repairs, share with D nonincreasing and T decreasing, median standardized RMS dose and active gates')
    for j,spec in enumerate(specs):
        a = (c['sign'][:,:,j]>0)&~s['before'][:,:,j]
        d = t['actualD'][:,:,j]-t['D0'][:,:,j]
        u = t['actualT'][:,:,j]-t['T0'][:,:,j]
        print(spec,a.sum(),np.array([(d[a]<=1.e-10*t['scale'][:,:,j][a]).mean(),
              (u[a]<-1.e-10*t['scale'][:,:,j][a]).mean(),np.median(t['rmsdose'][:,:,j][a]),
              np.median(t['active'][:,:,j][a])]))


if __name__ == '__main__':
    np.set_printoptions(precision=7,suppress=True,linewidth=150)
    for mode in sys.argv[1:] or ['main','repeat','tiny']:
        common(mode)
