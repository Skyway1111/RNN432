"""Cross terminal readout with the exact A support carried by h9 and the last threshold."""
import sys
import numpy as np
from scipy.special import ndtr

from blocks import cat
from report import Draws,line,show
from spec import *


def factors(w,x,ii,m,y,winner):
    a,r,o = unpack(w)
    h = cond(w,x)
    scale = np.sqrt(np.mean(h*h,axis=0))
    res = []
    for j in ii:
        pivot = h@r[j]
        if a[j]:
            g = ndtr(-pivot/a[j])
            lo,hi = (g,1.) if a[j]>0 else (0.,g)
        else:
            lo,hi = 0.,(pivot>0).astype(float)
        l = np.maximum(lo,m)
        u = np.minimum(hi,np.where(y>m,y,1.))
        width = (u-l).clip(min=0)
        integral = m*np.log1p(width/(1+m-u))-np.where(y<m,width,0.)
        G = np.bincount(winner,weights=integral*h[:,j],minlength=8)/len(x)
        O = o[:8,j]-o[9,j]
        V = o[:,j].mean()-o[9,j]
        res.append(np.r_[G,O,V,scale[j],abs(a[j])])
    return np.array(res)


def study(cache,n):
    early = np.load(HERE/'early_forecast.npz')
    src = dict(cat('pre',512),**cat('forecast',512)) if cache else dict(np.load(HERE/'cut.npz'))
    sites = np.column_stack((early['sites'][:,:,0],src['sites'][:,0]))[:n]
    weights = src['w'][:n,0]
    x = np.random.default_rng(TEST+1).normal(size=(8192,9))
    m,y = ndtr(x[:,:8].max(1)),ndtr(x[:,8])
    winner = x[:,:8].argmax(1)
    f = np.array([[factors(w,x,idx,m,y,winner) for w in ws] for ws,idx in zip(weights,sites)])
    return f,sites,early,src


def assess(n,cache):
    f,sites,early,src = study(cache,n)
    print('Gates/home labels cross, starts',n,'factor hash',digest(f))
    rng = Draws(n)
    all_same = (sites[:,0]==sites[:,2])&(sites[:,1]==sites[:,2])
    print('same assignment at all three observed ages',all_same.sum())
    truth = [early['terms'][:n,i,:2,-1].sum(1) for i in range(2)]+[src['terms'][:n,:2,-1].sum(1)]
    print('factor s, physical site selected at age, rows gate age columns readout age. Means and positive counts.')
    for i,time in enumerate(PRE):
        z = f[:,:,i]
        raw = np.einsum('bti,bti->bt',z[:,:,:8],z[:,:,8:16])
        np.testing.assert_allclose(raw[:,i],truth[i],atol=5e-14,rtol=0)
        print('RMS or input near zero counts',np.sum(z[:,:,17:]<1e-14,axis=(0,1)))
        for name,scale in [('rms',z[:,:,17]),('raw',np.ones_like(z[:,:,17])),('input',z[:,:,18])]:
            s = np.where(scale>1e-14,scale,1.)[:,:,None]
            gate = z[:,:,:8]/s
            D = gate@np.swapaxes(z[:,:,8:16]*s,1,2)
            V = gate.sum(2)[:,:,None]*(z[:,:,16]*s[:,:,0])[:,None,:]
            for vals,tag in ((D,'D'),(V,'veto')):
                print(name,time,tag,show(vals.mean(0).ravel()),'positive',(vals>0).sum(0).ravel())
            if name=='rms':
                for label,values in [('early gates late readout',D[:,0,2]),('late gates early readout',D[:,2,0]),
                                     ('readout avg',.5*(D[:,0,2]-D[:,0,0]+D[:,2,2]-D[:,2,0])),
                                     ('gate avg',.5*(D[:,2,0]-D[:,0,0]+D[:,2,2]-D[:,0,2])),
                                     ('interaction',D[:,2,2]-D[:,2,0]-D[:,0,2]+D[:,0,0])]:
                    line(str(time)+' '+label,values.mean(),rng.means(values))
                print('share O10-veto sign matches d_A by same unit age',((D.diagonal(axis1=1,axis2=2)*z[:,:,16])>0).mean(0))
                if all_same.any():
                    print('stable-only D',show(D[all_same].mean(0).ravel()))
    print('Counterfactual products only. Assignment at 8192 applied to earlier states is retrospective.')


if __name__=='__main__':
    assess(int(sys.argv[2]),sys.argv[1]=='cache')
