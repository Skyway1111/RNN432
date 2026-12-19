"""Does the square edit generate useful strict comparisons? How hard is the prediction?"""
import numpy as np

from behavior import analyze, changes, stat
from common import load
from experiment import MODES, CONTRAST, sites


def square(z,f):
    where = np.searchsorted(f['seed'],z['seed'])
    d = f['delta'][where]
    marked = d!=0
    s = np.sign(d[marked])
    print('P2 marked controls, signed comparisons n',len(s))
    for name in ['both','m','v','square']:
        k = MODES.index(name)*4
        w = z['snaps'][marked,-1,k:k+4]
        a,q = analyze(w,[(0,1),(3,2)])
        for label in ['both','useful','same_both','both_active','strict','wrongstrict','tie','acc','acc1']:
            stat(name+' signed '+label,s*(a[label].astype(float)@CONTRAST))
        changes(name+' held input, raw (no sign)',q.mean(1))


def simpler(f,z):
    # Sort by larger input and choose it positive. Training is equivariant to a
    # cell permutation and simultaneous input/contrast sign inversion.
    w = f['start']
    a,b,d,e = sites(w).T
    r,t,u,v = w[:,2:6].T
    j = abs(a)<abs(b)
    key = lambda x,y: np.where(j,y,x)
    p = np.sign(key(a,b))
    x = np.column_stack([p*key(a,b),p*key(b,a),p*key(d,e),p*key(e,d),
                         key(r,v),key(t,u),key(u,t),key(v,r)])
    y = (z['grid'][:,-1]==0)@CONTRAST
    loss = (f['delta']-y)**2
    def standard(a):
        return (a-a.mean(0))/np.maximum(a.std(0),1.e-10)
    for signs in [False,True]:
        data = np.column_stack([x,p[:,None]*f['sign']]) if signs else x
        a = standard(data)
        dist = (a*a).sum(1)
        d2 = dist[:,None]+dist[None,:]-2*(a@a.T)
        np.fill_diagonal(d2,np.inf)
        near = np.argsort(d2,axis=1)[:,:64]
        print('empirical LOO, supplied pulse signs',signs,'polar MSE',loss.mean())
        def score(label,g):
            e = (g-y)**2
            print(label,'MSE',e.mean())
            stat('paired MSE gain polar vs '+label,e-loss)
        for k in (1,8,32,64):
            score(f'{k}-NN',y[near[:,:k]].mean(1))
        h = np.column_stack([a,np.sign(data[:,1:4])])
        i,jj = np.triu_indices(h.shape[1])
        basis = standard(np.column_stack([h,h[:,i]*h[:,jj]]))
        # Fixed transductive basis, LOO labels via the linear smoother identity.
        mat = np.column_stack([np.ones(len(y)),basis])
        for reg in [1.,100.]:
            penalty = np.eye(mat.shape[1])*reg
            penalty[0,0] = 0
            m = np.linalg.solve(mat.T@mat+penalty,mat.T)
            leverage = (m.T*mat).sum(1)
            g = y+(mat@(m@y)-y)/(1-leverage)
            score(f'quadratic ridge {reg}',g)


if __name__=='__main__':
    f = load('forecast')
    square(load('controls'),f)
    simpler(f,load('pulse'))
