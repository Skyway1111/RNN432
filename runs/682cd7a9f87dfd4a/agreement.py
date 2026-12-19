"""Compare mean gate recovery to recovery on the very same H examples."""
import sys

from report import Draws,line,show
from score import FID,Panel
from spec import *

NAMES = ('N','U','A','V','A+read')
BITS = 2*len(NAMES)


def compute(n):
    x = Panel().h
    ids = [ARMS.index(k) for k in NAMES]
    with np.load(HERE/'active.npz') as f:
        w = f['w'][:n,ids]
    sites = np.load(HERE/'cut.npz')['sites'][:n,0]
    counts = np.empty((n,2**BITS),np.uint16)
    for i,(row,j) in enumerate(zip(w,sites,strict=True)):
        code = np.zeros(len(x),int)
        for k,model in enumerate(row):
            h = cond(model,x)
            z = h@unpack(model)[2].T
            code += (h[:,j]>0)<<(2*k)
            code += (z[:,9]>z[:,:9].max(1))<<(2*k+1)
        counts[i] = np.bincount(code,minlength=counts.shape[1])
    print('paired gates and strict hits',n,digest(counts))
    if n==512:
        np.save(HERE/'agreement.npy',counts)
    return counts


def report(counts):
    n = len(counts)
    size = 8192
    assert np.all(counts.sum(1)==size)
    mass = counts.astype(float)/size
    bits = ((np.arange(2**BITS)>>np.arange(BITS)[:,None])&1).astype(bool)
    g,y = (dict(zip(NAMES,bits[k::2])) for k in (0,1))
    scores = np.load(HERE/'active.npz')['scores'][:n]
    for measure,field in [(g,'openH'),(y,'accH')]:
        for k in NAMES:
            np.testing.assert_array_equal(mass@measure[k],scores[:,ARMS.index(k),FID.index(field)])
    print('\nPost hoc paired H transitions. All gate and target counts exact, n',n)
    print('mean abs per-start rate gap, disagreement, fraction newly closed, target gain and loss when closing')
    print('Closing means changing a false opening to closed, regardless of N.')
    boot = Draws(n)
    for a,b in [('N','U'),('N','A'),('N','V'),('N','A+read'),('A','V'),('A','A+read')]:
        close = g[a]&~g[b]
        print(a,'to',b,show([abs(mass@g[a]-mass@g[b]).mean(),(mass@(g[a]^g[b])).mean(),
                              (mass@close).mean(),(mass@(close&~y[a]&y[b])).mean(),(mass@(close&y[a]&~y[b])).mean()]))
    for field,states in [('open',g),('correct',y)]:
        start = states['A']^states['N']
        for arm in ('V','A+read'):
            end = states[arm]^states['N']
            restored,broken = mass@(start&~end),mass@(~start&end)
            diff = restored-broken
            np.testing.assert_array_equal(diff,mass@start-mass@end)
            for k,z in [('restored',restored),('new disagreement',broken),('net',diff)]:
                line(arm+' '+field+' vs N '+k,z.mean(),boot.means(z))
            base = mass@start
            rates = boot.means(base)
            if np.all(rates>0):
                line(arm+' '+field+' net fraction of disagreement',diff.mean()/base.mean(),
                     boot.means(diff)/rates)
    print('A to V gate transitions. Shares of all cases. Columns mass, N open, N correct, '
          'A correct, V correct, fixed, damaged, net.')
    for a in (0,1):
        for v in (0,1):
            group = (g['A']==a)&(g['V']==v)
            before,after = y['A'],y['V']
            metrics = [group,g['N'],y['N'],before,after,~before&after,before&~after]
            vals = mass@(np.stack(metrics)&group).T
            print(a,v,show(np.r_[vals.mean(0),vals[:,5].mean()-vals[:,6].mean()]))


if __name__=='__main__':
    report(np.load(HERE/'agreement.npy') if sys.argv[1]=='report' else compute(int(sys.argv[1])))
