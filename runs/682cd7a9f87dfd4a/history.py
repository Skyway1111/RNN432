"""Sign and role before the primary intervention. No edited models."""
import sys
import numpy as np
from az.zoo import flat,initialize
from blocks import cat
from spec import *


def history(cache):
    cut = dict(cat('pre',512),**cat('forecast',512)) if cache else dict(np.load(HERE/'cut.npz'))
    early = np.load(HERE/'early_forecast.npz')
    seeds = np.arange(512)
    init = np.stack([flat(initialize(FIRST+int(i))) for i in seeds])
    w = np.concatenate((init[:,None],cut['w'][:,0]),1)
    sites = np.column_stack((early['sites'][:,:,0],cut['sites'][:,0]))
    print('Initial and pre-cut beta. tsel, time, same as j8192, mean, >0, >.75, last veto positive, last most negative, input positive')
    for jtime,j in zip(PRE,sites.T):
        for k,age in enumerate([0,*PRE]):
            beta = -w[seeds,k,16+17*j]
            read = w[:,k,272:].reshape(-1,10,16)[seeds,:,j]
            print(jtime,age,(j==sites[:,2]).sum(),beta.mean(),(beta>0).sum(),(beta>.75).sum(),
                  (read[:,9]<read.mean(1)).sum(),(read.argmin(1)==9).sum(),(w[seeds,k,j]>0).sum())
    print('Prospective signs and retrospective same-site overlap. time, dA, dA positive, dA negative, nonzero, H, low, earlier')
    for age,t in zip(PRE,[*early['terms'].transpose(1,0,2,3),cut['terms']]):
        dA = t[:,:2,-1].sum(1)
        print(age,dA.mean(),(dA>0).sum(),(dA<0).sum(),(dA!=0).sum(),
              t[:,0,-1].mean(),t[:,1,-1].mean(),t[:,:2,:-1].sum((1,2)).mean())
    past = -w[seeds[:,None],np.arange(w.shape[1]),16+17*sites[:,2,None]]
    print('Sign strings (+ inhibitory) on the 8192-selected cell, retrospectively')
    for pattern in np.unique(past>0,axis=0):
        print(''.join('+' if x else '-' for x in pattern),((past>0)==pattern).all(1).sum())


if __name__=='__main__':
    history(sys.argv[1]=='cache')
