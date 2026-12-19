"""Post hoc decomposition of wrong-teacher accuracy on new inputs and inspected weights."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

from core import ROOT, keys, setup
import report
from score import forward


def examine(w, seed):
    x = np.random.default_rng(seed).normal(size=(32768,10))
    i = np.arange(len(x))
    m, s, t, v, r = np.argsort(-x, axis=1)[:, :5].T
    a = ndtr(-x[i,m])
    T, V, R = (ndtr(x[i,j]) for j in (t,v,r))
    z_first, h_first = a>T-V, a>V-R
    p = 1-np.maximum(0, 1-a/T)**7
    target = np.where(z_first, m, t)
    def metrics(weights):
        z = forward(weights, x)
        c = z.argmax(1)
        choose = (c==m).astype(float)-(c==t)
        sign = np.sign(z[i,m]-z[i,t])
        support = abs(choose)/2
        preference = (z_first-.5)*choose
        acc = c==target
        assert np.array_equal(acc, support+preference)
        return [acc.mean(), support.mean(), preference.mean(), (.5+(z_first-.5)*sign).mean(),
                ((z_first-p)*choose).mean(), ((z_first-p)*sign).mean(), ((h_first-p)*sign).mean(),
                (z[i,s]-z[i,target]).mean(), (c==s).mean()]
    print('POST HOC n10 new PCG64', seed, 'rows', len(x))
    print('step arm Z_accuracy half_support preference Z_pair Z_full_residual Z_pair_residual H_pair_residual CE_Z_minus_N N_accuracy')
    for step in (4096,12288):
        rows = {}
        for k in ('NZCHJ' if step==4096 else 'NZCH'):
            weights = w[:, keys(10).index((k,step))]
            rows[k] = np.array([metrics(v) for v in weights])
            print(step, k, *(f'{v:.7f}' for v in rows[k].mean(0)))
        for label, j in [('accuracy',0), ('half support',1), ('preference',2), ('pair',3)]:
            report.summary('C-Z '+label, rows['C'][:,j]-rows['Z'][:,j])
        for label, j in [('full residual',4), ('pair residual',5), ('CE_Z minus CE_N',7)]:
            report.summary('Z '+label, rows['Z'][:,j])
        report.summary('H own pair residual', rows['H'][:,6])
        report.summary('Z pair residual Z-H', rows['Z'][:,5]-rows['H'][:,5])
        report.summary('H pair residual H-Z', rows['H'][:,6]-rows['Z'][:,6])


if __name__=='__main__':
    setup()
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
    w = np.load(folder/'actual10.npz')['w'].astype(float)
    report.draws = np.random.default_rng(929400).integers(len(w),size=(20000,len(w)))
    for seed in (929920,929921):
        examine(w, seed)
