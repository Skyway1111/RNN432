"""No-fit signal versus noise comparison, computed after forecast freeze."""
from pathlib import Path
import sys

import numpy as np

from exact import orders
from noise import epsilon, COLUMNS
from report import Report, ALL, interval
from task import CELLS, LENGTHS, STOPS, ROOT


def forecast(report,data,t):
    eps = np.array([epsilon(d,t) for d,n in CELLS])
    g,v = data[:,:,0],data[:,:,1:].mean(2)
    boot = report.draw
    def means(x):
        a = x.transpose(1,0,2)
        return (boot@a.reshape(report.count,-1)).reshape(len(boot),len(CELLS),-1)
    for j,label in enumerate(('raw','Adam')):
        s = means(g[:,:,j])
        r = means(v[:,:,j])
        for k,alpha in [('mean',0.),('row',1.),('mixed',eps[None,:,None])]:
            moment = s*(1-alpha)+r*alpha
            with np.errstate(divide='ignore',invalid='ignore'):
                pred = moment[:,:,1:]/np.where(moment[:,:,:1]>0,moment[:,:,:1],np.nan)
            yield k+label,pred


def main(path):
    report = Report(path/'metrics.npz')
    data = np.load(path/'noise.npz')['data']
    assert data.shape==(len(CELLS),report.count,3,2,len(COLUMNS))
    power = {}
    for n in LENGTHS:
        a,b,c = orders(n)[2]
        power[n] = float((a+b-2*c)/2)
    controls = np.array([[0,0,power[n],1-power[n]] for d,n in CELLS])
    print('Auxiliary forecast. Signal + noise. Mean-only, single-example only, weighted sum. No fitted parameters.')
    print('LF, JI = hard causal t differences. K = t(K;Z), mse = K error to Z relative to staying with N.')
    for t in STOPS:
        names = [f'{t}.{k}' for k in ('diff.LF','diff.JI','Z.K','Z.K.mse')]
        actual = np.stack([report.values(k,ALL,True) for k in names],axis=-1)
        preds = {'geometry':controls[None],'R0':np.array([1.,1.,1.,0.])[None,None]}
        preds.update(forecast(report,data,t))
        print('\n',t,'RMSE over cells, conditional on common integration panels')
        for subset,sl in [('LF,JI',slice(2)),('K,mse',slice(2,4))]:
            errors = {k:np.sqrt(np.mean((x[:,:,sl]-actual[:,:,sl])**2,(1,2))) for k,x in preds.items()}
            for k,x in errors.items():
                print(f'{subset:<6} {k:<11} {interval(x)}')
            for k in ('geometry','meanraw','meanAdam','mixedraw','rowAdam'):
                print(f'{subset:<6} {k} RMSE minus mixedAdam {interval(errors[k]-errors["mixedAdam"])}')
        print('n  LF(actual meanAdam mixedAdam)   JI(...)   K(...)   mse(...)')
        for n in LENGTHS:
            sel = [j for j,(d,k) in enumerate(CELLS) if k==n]
            row = np.stack([u[0,sel].mean(0) for u in (actual,preds['meanAdam'],preds['mixedAdam'])]).T
            print(n,*[f'{x:.6f}' for x in row.ravel()])
        for k in ('meanraw','meanAdam','mixedraw','mixedAdam'):
            print(k,'nonfinite estimated ratios in central cell table',np.count_nonzero(~np.isfinite(preds[k][0])))
    print('P uses common sqrt of average N,Z expected squared batch gradient. Real Adam sees separate moments,')
    print('varying states, occasional weak coordinates and changing gates. Ratio estimates involve correlated terms.')
    print('Proposed test only, d16 n10 at 128. Keep P fixed and average extra independent label contrasts.')
    first,p1,p2 = data[CELLS.index((16,10)),:,:,1].sum(0)
    for k in (1,4,8):
        eps = epsilon(16,128)/k
        moment = (1-eps)*first+eps*(p1+p2)/2
        print('batches',k,'forecasts LF JI K mse',moment[1:]/moment[0])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
