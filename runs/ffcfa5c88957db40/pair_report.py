"""Only one dependence changes. Independent panels share no future data."""
import sys
import numpy as np
from couple import LABELS,TIMES,load
from report import Stats,agree
from run import digest

ROOT=2229100


def rms(x,y):
    return np.sqrt(x/y)


def cross(a,b):
    # Each cluster of two selected orientations has a common batch history.
    # Average all pairs of observations from distinct replicas of this prefix.
    a,b=a.mean(-1),b.mean(-1)
    count=a.shape[1]
    return (a.sum(1)*b.sum(1)-(a*b).sum(1))/(count*(count-1))


def results(p,o,which,draws):
    ix=np.where(p['selector']==which)[0]
    p={k:v[ix] for k,v in p.items()}
    z=o[ix]
    labels=['future risk','current gap'][which]
    print('\nSelection by',labels,'n',len(ix),'replicas',o.shape[1])
    print('forecast endpoint mass and log selection score quantiles',np.quantile(p['mass'],[0,.5,1]),
          np.quantile(p['rank'],[0,.5,1]))
    print('post forecast H L N S')
    for k in ['variance','paired','independent']:
        print(k,p[k].mean(0))
    s=Stats(len(ix),which,draws)
    s.seed=ROOT
    gap=z[...,:2]
    diff=gap[...,1]-gap[...,0]
    win=z[...,2:4]
    a,b=p['pair'].T
    independent=2*cross(win==a[:,None,None,None,None],win==b[:,None,None,None,None])
    variance=(gap**2).mean((1,4))-cross(gap,gap)
    print('step  arm      RMSgap   win flip  ray mass  target U  independent winner flip  single variance')
    for j,t in enumerate(TIMES):
        for k,label in enumerate(LABELS):
            print(f'{t:4}   {label}  ',*['%.8f'%x for x in
                    (np.sqrt(np.mean(diff[:,:,j,k]**2)),*z[:,:,j,k,4:7].mean((0,1)),
                     independent[:,j,k].mean(),variance[:,j,k].mean())])
    j=1
    d=diff[:,:,j]
    y=z[:,:,j]
    h=p['direct']
    s.section('Complementary, ordinary recovery +32')
    validate=not which
    s.add('H/L RMS gap separation',d[:,:,0]**2,d[:,:,1]**2,fn=rms,lo=1.5 if validate else -np.inf)
    for k,label in enumerate(LABELS):
        lo,hi=(.65,1.4) if validate and k<2 else (-np.inf,np.inf)
        s.add(f'{label} RMS forecast/observed',p['variance'][:,k],d[:,:,k]**2,fn=rms,lo=lo,hi=hi)
    s.add('H/L flips between selected column winners',y[:,:,0,4],y[:,:,1,4],lo=1.3 if validate else -np.inf)
    s.add('H/L shared mass switched on selected ray',y[:,:,0,5],y[:,:,1,5])
    s.add('H/L U over all inputs',y[:,:,0,6],y[:,:,1,6])
    s.add('H sign of gap difference',agree(h[:,:,0],d[:,:,0]),lo=.70 if validate else -np.inf)
    s.add('H sign of signed decision D',agree(h[:,:,0],y[:,:,0,7]))
    s.add('H minus L winner flip rate',y[:,:,0,4]-y[:,:,1,4])
    s.add('H minus L switched mass',y[:,:,0,5]-y[:,:,1,5])
    for x,y0 in [(0,1),(2,3)]:
        label=f'{LABELS[x]}−{LABELS[y0]}'
        actual=d[:,:,x]**2-d[:,:,y0]**2
        s.add(f'{label} squared gap separation',actual)
        s.add(f'{label} predicted / measured change',p['variance'][:,x]-p['variance'][:,y0],actual)
        # The frozen diagonal approximation changed K only. Removing C_ab also
        # removes the entire N−S contrast for fixed assignments.
        diagonal=p['diag'][:,x]-p['diag'][:,y0] if x==0 else np.zeros(len(ix))
        s.add(f'{label} diagonal prediction / measured',diagonal,actual)
        s.add(f'{label} observed single variance change',variance[:,j,x]-variance[:,j,y0])
        s.add(f'{label} quarter predicted / measured single',
              .25*(p['variance'][:,x]-p['variance'][:,y0]),variance[:,j,x]-variance[:,j,y0])
        s.add(f'{label} independent winner flip rate',independent[:,j,x]-independent[:,j,y0])
    s.section('Competing signed H forecasts and stability')
    for k,label in enumerate(('dynamic','frozen GN','no feedback')):
        s.add(f'{label} H sign accuracy',agree(h[:,:,k],d[:,:,0]))
        s.add(f'{label} H MAE',abs(h[:,:,k]-d[:,:,0]))
        s.add(f'{label} H raw R²',(h[:,:,k]-d[:,:,0])**2,d[:,:,0]**2,fn=lambda x,y:1-x/y)
        if k:
            s.add(f'{label} H RMS forecast/observed',p['baselines'][:,k-1,0],d[:,:,0]**2,fn=rms)
    for j,t in enumerate(TIMES):
        s.add(f'+{t} H−L changed mass on ray',z[:,:,j,0,5]-z[:,:,j,1,5])
        s.add(f'+{t} H−L winner flips',z[:,:,j,0,4]-z[:,:,j,1,4])
        s.add(f'+{t} H−L independent winner flips',independent[:,j,0]-independent[:,j,1])
        s.add(f'+{t} H sign from +32 coins',agree(h[:,:,0],diff[:,:,j,0]))
    s.show()
    print('index j a b    mass  gap_pred   H_win_pred  H/L actual winner flip rates')
    for i in range(len(ix)):
        print(int(p['idx'][i]),int(p['column'][i]),int(a[i]),int(b[i]),
              *['%.7f'%x for x in [p['mass'][i],p['mean'][i],p['paired'][i,0],
                                   y[i,:,0,4].mean(),y[i,:,1,4].mean()]])


def report(name,draws=20000):
    p=load(name,'forecast')
    o=load(name,'outcome')
    print('Selector seal',digest(p))
    print('Column outcome seal',digest(o))
    z=o['observed']
    assert len(z)==len(p['idx'])
    for j in range(2):
        results(p,z,j,draws)
    # Preserve overlap in bootstrap weights while conditioning on both selected lists.
    ids,index=np.unique(p['idx'],return_inverse=True)
    a,b=np.zeros((2,2,len(ids)))
    for j in range(2):
        mask=p['selector']==j
        a[j,index[mask]]=z[mask,:,1,0,4].mean(1)
        b[j,index[mask]]=1
    print('\nUnique starts in selection union',len(ids),'shared',len(index)-len(ids))
    s=Stats(len(ids),2,draws)
    s.seed=ROOT
    s.add('future risk − current-only H winner flip rate',a[0],b[0],a[1],b[1],fn=lambda w,x,y,z:w/x-y/z,lo=0.)
    s.show()


if __name__=='__main__':
    report(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 20000)
