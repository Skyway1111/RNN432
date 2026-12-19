"""Use the adjoint of the coupled local response to price alternative credit pathways."""
import sys
from time import monotonic
from scipy.stats import spearmanr

from analytic import panels,FIELDS
from response import curvature,STEPS
from spec import *


def adjoint(h,v,idx):
    q = np.zeros(432)
    q[idx] = 1
    m = np.zeros_like(q)
    g = np.zeros_like(q)
    for t in reversed(range(CUT,CUT+STEPS)):
        rate = LR[t]/(1-.9**(t+1))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
        m += rate*q
        g += .1*m
        q = (1-.001*LR[t])*q-.1*(h.T@m)
        m *= .9
    return g


def compute(start,n):
    tick = monotonic()
    cut = dict(np.load(HERE/'cut.npz'))
    expected = np.load(HERE/'response_cut.npz')['calibration'][:,-1]
    x = panels(TEST)[2]
    stored = []
    for i in range(start,start+n):
        w,m,v = cut['state'][i,0].astype(float)
        idx = 16+17*cut['sites'][i,0]
        h = curvature(w,x)
        g = adjoint(h,v,idx)
        np.testing.assert_allclose(g[idx]*cut['forecast'][i,FIELDS.index('dA')],expected[i],rtol=1e-9,atol=1e-12)
        if i==start:
            force = np.random.default_rng(DEV+2478).normal(size=432)
            a,b = np.zeros(432),np.zeros(432)
            for t in range(CUT,CUT+STEPS):
                b = .9*b+.1*(force-h@a)
                a = (1-.001*LR[t])*a+LR[t]/(1-.9**(t+1))*b/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
            print('random dense force, actual and predicted',a[idx],force@g)
            np.testing.assert_allclose(a[idx],force@g,rtol=1e-9,atol=1e-12)
        stored.append(g)
    values = np.stack(stored)
    assert np.isfinite(values).all()
    print('response adjoint block',start,n,digest(values),'seconds',monotonic()-tick)
    if n==256:
        np.save(CACHE/f'adjoint{start}.npy',values)


def pack(n):
    x = np.concatenate([np.load(CACHE/f'adjoint{i}.npy') for i in range(0,n,256)])
    assert x.shape==(n,432)
    print('all response rows',x.shape,digest(x))
    np.save(HERE/'offsite.npy',x)


def report():
    from report import Draws,line,show
    z = np.load(HERE/'offsite.npy')
    n = len(z)
    cut = {k:v[:n] for k,v in np.load(HERE/'cut.npz').items()}
    j,k = cut['sites'].T
    i = np.arange(n)
    s = z[:,16:272].reshape(n,16,16)
    self_gain = s[i,j,j]
    pred = dict(zip(FIELDS,cut['forecast'].T))
    shift = pred['dA']*self_gain
    np.testing.assert_allclose(shift,np.load(HERE/'response_cut.npz')['calibration'][:n,-1],rtol=1e-9,atol=1e-12)
    r = (s[i,j]*cut['row']).sum(1)-shift
    c = (s[i,:,j]*cut['col']).sum(1)-shift
    f = cut['terms']
    tags = {'U':pred['dA'],'dH':f[:,0,-1],'dL':f[:,1,-1],'dB':pred['dB'],
            'dD':f[:,4:,-1].sum(1),'dAB':f[:,:4,-1].sum(1),'dC':pred['dC'],
            'early':pred['dA_earlier'],'self':pred['dAall'],'t9':f[:,:2,-2].sum(1),
            'veto':pred['dA_veto64']/pred['gain'],'CEh':pred['ce64']/pred['gain']}
    estimates = {('N',name):v*self_gain for name,v in tags.items()}
    estimates.update({('N','row'):r,('N','col'):c,('N','other'):s[i,k,k]*pred['dA'],
                      ('V','A'):shift,('A+row','A'):r,('A+col','A'):c,
                      ('A+self','A'):pred['dAall']*self_gain,('A+early','A'):pred['dA_earlier']*self_gain,
                      ('C+dA','C'):shift,('C+dC','C'):pred['dC']*self_gain,
                      ('B+dB','B'):pred['dB']*self_gain,('AB+dA','AB'):shift})
    history = np.load(HERE/'active.npz')['history'][:n,:,1].clip(-.5,1.5).astype(float)
    boot = Draws(n)
    print('\nPost hoc transfer of response row. Same open primary cohort, no fitted scale, n',n)
    print('arm contrast, predicted mean, actual mean, zero RMSE, local RMSE, Spearman, strict sign hits, ties')
    tests = []
    for (a,b),expected in estimates.items():
        actual = history[:,ARMS.index(a)]-history[:,ARMS.index(b)]
        mse = (actual-expected)**2
        cor = spearmanr(actual,expected).statistic
        print(a+'−'+b,show([expected.mean(),actual.mean(),np.sqrt(np.mean(actual**2)),
                             np.sqrt(mse.mean()),cor]),(expected*actual>0).sum(),(actual==0).sum())
        if b in ('row','col'):
            point,rep = boot.rank(actual,expected)
            line('rho N minus '+b,point,rep,.30)
            tests.append([actual**2,mse])
    base,err = np.mean(tests,0)
    print('joint RMSE, zero and off-diagonal forecast',np.sqrt(base.mean()),np.sqrt(err.mean()))
    line('.90 × zero minus coupled RMSE',.9*np.sqrt(base.mean())-np.sqrt(err.mean()),
         .9*np.sqrt(boot.means(base))-np.sqrt(boot.means(err)),0.)


if __name__=='__main__':
    if sys.argv[1]=='pack':
        pack(int(sys.argv[2]))
    elif sys.argv[1]=='report':
        report()
    else:
        compute(*map(int,sys.argv[1:3]))
