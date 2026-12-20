"""Descriptive contrasts with pointwise paired percentile intervals."""
import numpy as np
from report import load,HERE,START
from scipy.stats import spearmanr

def table(values,mask,key):
    n=mask.sum()
    rng=np.random.default_rng(key)
    stats=np.stack(list(values.values()),1)[mask]
    draws=rng.multinomial(n,np.full(n,1/n),size=20000)@stats/n
    for label,x,(lo,hi) in zip(values,stats.T,np.quantile(draws,[.025,.975],0).T):
        print(f'{label:28} {x.mean():10.6g} [{lo:10.6g},{hi:10.6g}] median {np.median(x):10.6g}')

def report():
    for age,rep in ((131072,0),(131072,1),(65536,0)):
        z=load(age,rep)
        high=z['high']
        arms=list(z['arms'])
        def v(k,m,t=-1):return z['val'][:,t,arms.index(k),list(z['metrics']).index(m)]
        def s(k,t=-1):return z['s'][:,t,arms.index(k)]
        print('\nDESCRIPTIVE high group',age,rep,'n',high.sum())
        for t in (0,-1):
            frac=v('N','veto',t)/v('N','var',t)
            print('native at',t,'pooled veto share, median share, top 5 share, high contribution to total',
                  v('N','veto',t).sum()/v('N','var',t).sum(),np.median(frac),
                  np.sort(v('N','veto',t))[-5:].sum()/v('N','veto',t).sum(),
                  v('N','veto',t)[high].sum()/v('N','veto',t).sum())
        data={'S growth':s('N')-s('N',0),'N-K':s('N')-s('K'),'P-K':s('P')-s('K'),
              'Pm-G':s('Pm')-s('G'),'N-B':s('N')-s('B'),'N-F':s('N')-s('F'),
              'N-E':s('N')-s('E'),'N-W':s('N')-s('W'),'N-D':s('N')-s('D'),
              'D gain':s('D')-s('N',0),'L-N':s('L')-s('N'),'N-T':s('N')-s('T'),
              'native log RMS gain':.5*np.log(v('N','L2')/v('N','L2',0)),
              'native early max log gain':.5*np.log(v('N','early2')/v('N','early2',0)),
              'native gap log gain':.5*np.log(v('N','gap2')/v('N','gap2',0)),
              'normalized N-K log RMS':.5*np.log(v('N','L2')*v('K','gap2')/(v('K','L2')*v('N','gap2'))),
              'K-N early max log RMS':.5*np.log(v('K','early2')/v('N','early2')),
              'N-K log RMS':.5*np.log(v('N','L2')/v('K','L2')),
              'near exclusions fraction':z['means'][:,-1,1]/z['means'][:,-1,:3].sum(1),
              'native last wins among H':z['means'][:,-1,9]/z['means'][:,-1,7],
              'N buried by >20 among H':v('N','buried'),
              'K-N H last':v('K','Hlast')-v('N','Hlast')}
        for k in ('K','P','D','E','L','T','C','G'):
            for m in ('hit','Y','D','pair','Hhit','Ihit','ce','flip','wrong'):
                data[f'{k}-N {m}']=v(k,m)-v('N',m)
        table(data,high,START+7920+rep)
    for file in ('transition0','transition1','coupling0','coupling1'):
        if not (HERE/f'{file}.npz').exists():continue
        with np.load(HERE/f'{file}.npz') as f:z=dict(f)
        high=z['s0']>=100
        arms=list(z['arms'])
        print('\nDESCRIPTIVE high group',file,'n',high.sum())
        data={}
        if file.startswith('transition'):
            index=-2
            val=z['val'][:,0]
            which=('N','H10','H20','root','both','Iplus','D','confident','E','close','won','match','sham')
        else:
            index=-1
            val=z['val']
            which=('N','H10','scalar','receiver','readout','hidden','adaptive','mean','rotate')
        for k in which:
            ix=arms.index(k)
            data[f'{k} growth']=z['s'][:,index,ix]-z['s'][:,0,0]
            if k=='N':continue
            data[f'N-{k}']=z['s'][:,index,0]-z['s'][:,index,ix]
            for m in ('hit','Y','flip','D','gap2'):
                j=list(z['metrics']).index(m)
                data[f'{k}-N {m}']=val[:,ix,j]-val[:,0,j]
        table(data,high,START+7931)

    with np.load(HERE/'late.npz') as f:z=dict(f)
    print('\nDESCRIPTIVE terminal influence and midpoint attribution')
    high=z['high']
    def terminal(m,k='N'):
        return z['val'][:,list(z['arms']).index(k),list(z['metrics']).index(m)]
    energy=terminal('veto')
    order=np.argsort(energy)[::-1]
    print('largest five energies',z['ids'][order[:5]],energy[order[:5]])
    print('share from high',energy[high].sum()/energy.sum(),
          'pooled fraction removing top five',energy[order[5:]].sum()/terminal('var')[order[5:]].sum())
    for k in z['arms']:
        e=terminal('veto',k)
        print(k,'pooled energy relative to N',e.sum()/energy.sum(),
              'high relative',e[high].sum()/energy[high].sum(),
              'address changes high',np.sum((z['index'][:,-1,list(z['arms']).index(k)]!=z['j'])&high))
    a,b,c=(z[x][:,[0,-1],0] for x in ('a','old','last'))
    def delta(x):return x[:,1]-x[:,0]
    data={'input':delta(a)*(b-c).mean(1),'old':a.mean(1)*delta(b),'last':-a.mean(1)*delta(c)}
    np.testing.assert_allclose(sum(data.values()),delta(a*(b-c)),atol=1e-10)
    data.update({'N-K log RMS':.5*np.log(terminal('L2')/terminal('L2','K')),
                 'N-K log RMS top gap':.5*np.log(terminal('gap2')/terminal('gap2','K')),
                 'N-K earlier max log RMS':.5*np.log(terminal('early2')/terminal('early2','K'))})
    for m in ('hit','Y','D','pair','Hhit','Ihit','flip','wrong','ce'):
        data['K-N '+m]=terminal(m,'K')-terminal(m)
    table(data,high,START+7932)

if __name__=='__main__':report()
