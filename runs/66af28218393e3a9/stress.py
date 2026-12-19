"""Exploratory checks after the registered results. No added or removed starts."""
import sys
from pathlib import Path
import numpy as np

from report import Report, interval, select, diff
from exact import orders
from task import ROOT, START


def ratios(x):
    with np.errstate(invalid='ignore',divide='ignore'):
        return x[...,0]/np.sqrt(x[...,1]*x[...,2])


def main(path):
    rep = Report(path)
    print('Exploratory n5, predict sign of recurrent displacement dot for individual starts.')
    rows = list(select(5))
    for t in (128,512):
        actual = ratios(rep.stats[f'{t}.BC.r'][rows])
        a,b,c = orders(5)[2]
        methods = {'positive (labels)':np.full_like(actual,float(c)/np.sqrt(float(a*b))),
                   'negative (Hermite)':-np.ones_like(actual)}
        for k in ('G.zero','G.two','G.last','G.pair.unadjusted','G.pair.adam','1.BC.grad'):
            methods[k] = ratios(rep.stats[k][rows])
        print(t,'positive observations per width',np.sum(actual>0,axis=1).tolist())
        for k,x in methods.items():
            correct = .5+.5*np.sign(x)*np.sign(actual)
            p = rep.draw@correct.mean(0)/rep.count
            print(k,'sign hit',interval(p),'MAE',np.mean(abs(x-actual)))
    print('Pooled causal differences and d16 n10 sensitivity, 512. No outliers removed.')
    for name in ('diff.LF','diff.JI','q.LF','q.JI','bothq.JI','bothq.LF'):
        if name.startswith('diff.'):
            terms = {'512.'+name:1}
        else:
            metric,pair = name.split('.')
            terms = diff('512.'+metric+'.'+pair[0],'512.'+metric+'.'+pair[1])
        vals = [rep.stats[k][select(10,16)[0]] for k in terms]
        array = vals[0].copy()
        if len(vals)==2:
            np.testing.assert_array_equal(array[:,1:],vals[1][:,1:])
            array[:,0] -= vals[1][:,0]
        individual = ratios(array)
        loo = ratios(array.sum(0)-array)
        ix = np.argmax(array[:,1])
        print(name,'all',interval(rep.estimate(terms)),'n10',interval(rep.estimate(terms,select(10))),
              'd16 n10',interval(rep.estimate(terms,select(10,16))))
        print(' d16 n10 positive',np.sum(individual>0),'median',np.median(individual),
              'LOO range',np.min(loo),np.max(loo),'largest denominator seed',START+ix,
              'share',array[ix,1]/array[:,1].sum(),'estimate omitting that seed',loo[ix])
    for k in ('512.NZ.new','512.NZ.old','512.BC.new','512.BC.old','512.NR.new','512.NA.new'):
        print('d16 n10',k,interval(rep.estimate(k,select(10,16))))


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'metrics.npz')
