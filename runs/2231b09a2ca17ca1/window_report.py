"""Period-by-period signs and strength of the selected gate, paired by initialization."""
from crossover import *
from paired import Table,signs


def assess_windows(repeat=False):
    pred=load(ROOT/'window_pred.npz')
    z=load(ROOT/('window_repeat.npz' if repeat else 'window_obs.npz'))
    print('independent assessment repeat',repeat)
    if repeat:
        raw=load(ROOT/'window_obs.npz')['features'][:128]
        print('panel concordance E sign and identity',np.mean(raw[...,4]==z['features'][...,4]),
              np.mean(raw[...,9]==z['features'][...,9]))
    names=list(z['arms'])
    n=len(z['features'])
    t=Table(n,BOOT+7)
    print('P3 supplement. n',n,'here only, two letters denote successive training periods')
    print('log margin actual and pulse, input strength, spread, sign actual and pulse, self inhibition, actual and pulse RMS, site indices, hit')
    for name,q in zip(names,z['features'].mean(0)):print(name,q.round(6))
    def marker(name,j=4):return z['features'][:,names.index(name),j]
    for a,b in [('DN','CN'),('DU','CU'),('ND','NC'),('DC','CD'),('DD','CC')]:
        t.add(a+' minus '+b+' probability E+',marker(a)-marker(b),
              .04 if a=='DN' else 0 if a in ('DU','ND','DC') else -np.inf)
        t.add(a+' minus '+b+' real log RMS advantage',marker(a,0)-marker(b,0),.15 if a=='DN' else -np.inf)
        t.add(a+' minus '+b+' pulse sign',marker(a,5)-marker(b,5))
        t.add(a+' minus '+b+' self',marker(a,6)-marker(b,6),.03 if a=='DN' else -np.inf)
        t.add(a+' minus '+b+' accuracy',marker(a,11)-marker(b,11),
              -.012 if a=='DN' else -np.inf,.012 if a=='DN' else np.inf)
        t.add(a+' vs '+b+' sign switches',marker(a)!=marker(b))
    for j,key in [(4,'sign'),(9,'site')]:
        mismatch=lambda a,b:(marker(a,j)!=marker(b,j)).astype(float)
        exposure=(mismatch('DN','CN')+mismatch('DU','CU'))/2
        redraw=(mismatch('DN','DU')+mismatch('CN','CU'))/2
        t.add('exposure vs redraw '+key,exposure-redraw,.10 if j==4 else -np.inf)
        t.add('redraw '+key,redraw)
    features=pred['features'][:n]
    for k,suffix in enumerate('NU'):
        r=marker('D'+suffix)-marker('C'+suffix)
        a=features[:,list(pred['arms']).index('D')]-features[:,list(pred['arms']).index('C')]
        for j,label in enumerate(('real','pulse','strength','spread','persist','pulse sign','self')):
            t.ratio(suffix+' switch direction from '+label,signs(a[:,j],r)*(r!=0),r!=0,.6 if k==0 and j==0 else -np.inf)
        flip=(a[:,4]==0)&(r!=0)
        t.ratio(suffix+' same initial sign, exception direction',signs(a[:,0],r)*flip,flip!=0)
        t.ratio(suffix+' always positive majority in switches',r>0,r!=0)
        t.add(suffix+' sign advantage over constant, all starts',signs(a[:,0],r)-signs(1,r))
    for site in 'CD':
        x=features[:,list(pred['arms']).index(site)]
        true=marker(site+'N')
        t.add(site+' accuracy predicted E from own earlier E',true==x[:,4])
        t.add(site+' accuracy predicted E from earlier pulse sign',true==x[:,5])
    t.report()


if __name__=='__main__':
    assess_windows()
    assess_windows(True)
