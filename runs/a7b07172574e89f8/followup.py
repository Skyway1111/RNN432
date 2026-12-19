"""Exploratory audits of locked data. No retraining and no replacements of registered tests."""
import numpy as np
from base import A,B,C,D,E,J,K,L,ROOT,STAR,load,moments
from jobs import H,columns,PRIMARY
from prediction import probabilities,brier,point
from metrics import Panel,compare
from pressure import best_constant
from theory import qpair


def subgroup(s,z,pred):
    print('\nExploratory transfer within S. U contributes one first-entry state and both fresh suffixes.')
    sample=s['u'][s['take']]
    w=s['z'][s['take'],0]
    v=s['z'][s['take'],2]
    c=z['clock']
    sims=pred['c'][:,columns(PRIMARY)]
    f=probabilities(sims)
    truth=probabilities(c)
    truth_t=c[:,:,3]
    route=c[:,:,0]
    real=(route==1)|(route==2)
    predt=point(sims)
    for name,which in [('unselected U intersection',sample),('enriched',~sample)]:
        panel=Panel(z['seed'][which])
        print(name,'n starts, route counts, sustained',which.sum(),
              np.bincount(route[which].astype(int).ravel(),minlength=4),int((truth_t[which]<=H).sum()))
        for j,key in enumerate(('sustained','route','ordinal','Y')):
            obs=truth[j][which]
            estimate=f[j][which]
            base=np.broadcast_to(obs.mean(0),obs.shape)
            cost=brier(estimate,obs)
            panel.value(key+' Brier',cost)
            panel.value(key+' gain over within-group constant',brier(base,obs)-cost)
            if j==1:
                print('route prediction, observation',estimate.mean(0),obs.mean(0))
        score=abs(truth_t[which]-predt[which,None]).mean(1)
        panel.value('timing MAE',score)
        panel.value('timing gain over common median',abs(truth_t[which]-np.median(truth_t[which])).mean(1)-score)
        for j,key in [(0,'sustained'),(1,'route')]:
            out=truth[j][which]
            alt=probabilities(pred['c'][which][:,columns(7)])[j]
            primary=probabilities(sims[which,:8])[j]
            panel.value(key+' Brier gain over zero root at eight draws',brier(alt,out)-brier(primary,out))
    p=Panel(np.repeat(z['seed'],2))
    g=(f[1][:,1]>f[1][:,2])[:,None]
    ratio=(np.sqrt(v[:,L])+1e-8)/(np.sqrt(v[:,D])+1e-8)
    star=w[:,L]>STAR
    invariant=star&(w[:,D]**2>2*ratio*(1-w[:,L])**2)
    print('Restricted to trajectories known to reach one of the two cuts. This selection uses outcomes.')
    for name,alt in [('L*',star),('zero',w[:,L]>0),('invariant',invariant)]:
        win=(g==(route==1)).astype(float)-(alt[:,None]==(route==1))
        p.value('Q conditional accuracy gain over '+name,win,real)


def finite_tail(z):
    r=z['entry']
    rows=r[(r[:,5]>0)&(abs(r[:,6+A]*r[:,6+D])>.10)]
    print('\nLarge |AD| before route or through onset. n',len(rows))
    w=rows[:,6:14]
    q,u=qpair(w[:,L])
    grad=rows[:,30:38]
    local=np.c_[-w[:,D]*q+w[:,C]*np.log(2)/(2*np.pi*w[:,B]),-w[:,A]*w[:,D]*u,-w[:,A]*q]
    full=moments(w,True)[0][:,[A,L,D]]
    print('A,L,D batch gradient sign accuracy Q, polar')
    for x in (local,full):
        print(((grad[:,[A,L,D]]*x)>0).mean(0))


def reversals(s,z,pred):
    print('\nExact angular size of a transient readout reversal')
    i,j=pred['i'][:,:2].T
    poles=s['p'][s['take']][i]
    panel=Panel(pred['i'][:,4])
    for h,key in [(0,'first'),(1,'persistent')]:
        path=z['window'][i,j,h,:2,0]
        a,b,c,k,l,r,d,e=path.transpose(2,0,1)
        theta=-a*c/b
        delta=-r*b/a
        assert ((a<0)&(b>0)&(k<0)&(r<0)&(e<0)&(l+theta>0)).all()
        assert (d[:,0]<0).all() and (d[:,1]>0).all()
        alpha=-a[:,1]*d[:,1]
        V=-b[:,1]*e[:,1]
        q=(V*theta[:,1]-alpha*l[:,1])/(V+alpha)
        negative=(np.pi/2-np.arctan(q))/(2*np.pi)
        positive=(np.pi/2+np.arctan(delta.min(1)))/(2*np.pi)
        exact=compare(path[:,0],path[:,1],poles)[:,0]
        err=abs(exact-negative-positive)
        assert err.max()<1e-12
        print(key,'full signed cell max error',err.max())
        panel.value('X<0 contribution',negative)
        panel.value('X>0 cap contribution',positive)
        limit=(np.pi/2-np.arctan(theta[:,0]))/(2*np.pi)
        panel.value('MAE using prior θ only',abs(limit-exact))


def lag(z,pred):
    i,j=pred['i'][:,:2].T
    p=Panel(pred['i'][:,4])
    t=z['long'][i,j,:3]
    a=z['theta'][i,j]
    print('\nRetrospective P4 calibration. All but the constant use future state information.')
    y=t[:,1]
    barrier=t[:,2]
    fc=np.zeros((len(t),5))
    for h in range(5):
        test=p.group%5==h
        k=best_constant(a[~test],y[~test])[0][1]
        print('fold, fitted median cutoff, fitted lag',h,k,np.median((y-barrier)[~test]))
        q=a[test]>k
        fc[test,0]=np.median(y[~test])
        fc[test,1]=t[test,0]+np.median((y-t[:,0])[~test])
        fc[test,2]=barrier[test]+np.median((y-barrier)[~test])
        fc[test,3]=np.where(q.any(1),q.argmax(1),a.shape[1])
        fc[test,4]=z['long'][i[test],j[test],6]
    for label,x in zip(('common','first + lag','pressure + lag','fitted θ','θ=.5'),fc.T):
        p.value(label+' mean absolute error',abs(y-x))
        p.med(label+' median absolute error',abs(y-x))


if __name__=='__main__':
    s,z,f,p=[load(ROOT/(n+'.npz')) for n in ('screen','observe','forecast','pressure')]
    subgroup(s,z,f)
    finite_tail(z)
    reversals(s,z,p)
    lag(z,p)
