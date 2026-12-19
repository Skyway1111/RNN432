import sys
import numpy as np

from memory import END,NAMES
from model import ROOT,A,D,WORK
from stats import row,cond,decision,decisions,quantile,changed
from study import load,digest


def report(root):
    s=load(root/'screen.npz')
    p=load(root/'memorypred.npz')
    v=load(root/'memory.npz')
    trial=load(root/'trial.npz')
    n=len(v['seed'])
    sel=np.flatnonzero(s['take'])[:n]
    assert np.array_equal(s['seed'][sel],v['seed'])
    assert np.array_equal(p['seed'],v['seed'])
    print('\nP6 readout memory after unsuccessful entrances',n,digest(p),digest(v))
    print('N matches main at W and late',np.array_equal(v['w'][:,:,0,0],trial['nw'][:n,:,0,1]),
          np.array_equal(v['w'][:,:,0,1],trial['late'][:n,:,0]))
    assert np.array_equal(v['w'][:,:,0,0],trial['nw'][:n,:,0,1])
    assert np.array_equal(v['w'][:,:,0,1],trial['late'][:n,:,0])
    a=decision(v['w'],s['p'][sel])
    for j,label in enumerate(('warmup','late')):
        print(label)
        decisions(NAMES,a[:,:,:,j])
    x=v['clock']
    pr=p['clock']
    win=x[:,:,:,3]<=END
    turns=x[:,:,:,0]
    py=(pr[:,:,:,3]<=END).mean(1)
    loss=(py[:,None]-win[:,:,:5])**2
    const=(win[:,:,:5]-win[:,:,:5].mean((0,1)))**2
    print('arm, rates ever A<0<D, D positive, hazard cue, mean #prior returns, projected and immediate D credit, unc. first timing')
    for i,name in enumerate(NAMES):
        z=x[:,:,i]
        print(name,np.round([win[:,:,i].mean(),(z[:,:,2]<=END).mean(),(z[:,:,4]<=END).mean(),
              z[:,:,0].mean(),z[:,:,5].mean(),z[:,:,6].mean(),z[:,:,3].mean()],6))
    row('P6 N ever A<0<D',win[:,:,0],'>.20')
    cond('P6 prior failed episode | N ever',turns[:,:,0]>0,win[:,:,0],'>.60')
    row('P6 double−drop ever',win[:,:,3].astype(int)-win[:,:,2],'>.06')
    row('P6 prepay−N ever',win[:,:,5].astype(int)-win[:,:,0],'abs<.10')
    row('P6 Brier gain over per-arm constants',const-loss,'>.03')
    row('P6 censored N first simultaneous MAE',abs(x[:,:,0,3]-np.median(pr[:,:,0,3],axis=1)[:,None]),'<3500')
    print('Gaussian field forecast vs observed rates and Brier')
    for i,name in enumerate(NAMES[:5]):
        print(name,py[:,i].mean(),win[:,:,i].mean(),loss[:,:,i].mean(),const[:,:,i].mean())
    for i in range(1,len(NAMES)):
        row(NAMES[i]+'−N ever',win[:,:,i].astype(int)-win[:,:,0])
        row(NAMES[i]+'−N timing',x[:,:,i,3]-x[:,:,0,3])
        row(NAMES[i]+'−N Y late',a[:,:,i,1,0]-a[:,:,0,1,0])
        row(NAMES[i]+' vs N discordance',win[:,:,i]!=win[:,:,0])
    quantile('Projected 64-step charge per N trajectory',x[:,:,0,5])
    quantile('N realized D motion across failed excursions',x[:,:,0,6])
    quantile('N sum of absolute mD increments available on returns',x[:,:,0,7])
    for j in (2,3,5,6):
        print(NAMES[j],'mean number of edits and L1 m corrections',
              x[:,:,j,0].mean(),x[:,:,j,7].mean())
    row('D became positive before joint',
        (x[:,:,0,2]<x[:,:,0,3])&(x[:,:,0,2]<=END))
    print('Late drop to double')
    changed(v['w'][:,:,2,1],v['w'][:,:,3,1],s['p'][sel])
    print('Late N→drop')
    changed(v['w'][:,:,0,1],v['w'][:,:,2,1],s['p'][sel])


if __name__=='__main__':
    report(ROOT)
