"""Post-outcome diagnostics of forecast misses. No new trajectories or held-out claims."""
from archive import *
from forecast import B2
from gauge import ROLES
from report import estimate,oriented


def drift(meta,f,q,kind):
    n=len(q['seed'])
    names=arms_for(kind)
    meta=select(meta,slice(n))
    origin=oriented(meta['duo'][:,0,None,0],meta)[:,0]
    first=oriented(q['snaps'][:,0],meta)-origin[:,None]
    residual=(first[:,:,:2]-meta['lam'][:,None]*first[:,:,2:])**2
    # Replace conditional instantaneous variance by vhat_K. Drop eps in the cancellation.
    ema=2*B2*meta['lam']**2
    later=oriented(q['snaps'][:,1],meta)
    active=sides(q['snaps'][:,1])==0
    print(kind,n,'+64 comparison. MSE ratio vs zero, forecast mean, actual mean')
    for col,tag in enumerate(['A','C']):
        obs=residual[:,names.index('I'),col]-residual[:,names.index('I'+tag),col]
        # Two fixed cut rules. Fit one scale in each stratum, omitting the scored start.
        for label,groups in [('mean',np.zeros(n,int)),('Z>0',meta['warm']),('near',meta['near'])]:
            ids=groups.astype(int)
            pred=(np.bincount(ids,weights=obs)[ids]-obs)/(np.bincount(ids)[ids]-1)
            print(tag,label,'leave-one-out MSE / zero',((obs-pred)**2).mean()/(obs**2).mean())
        for key,pred in [('registered',f['F'][:n,col]),('vhat_K',ema[:,col])]:
            print(tag,key,((obs-pred)**2).mean()/(obs**2).mean(),pred.mean(),obs.mean())
            if key=='vhat_K':
                estimate('MSE gain of vhat_K over zero',obs**2-(obs-pred)**2)
                estimate('MSE gain of vhat_K over registered',(obs-f['F'][:n,col])**2-(obs-pred)**2)
        i=names.index('I')
        j=names.index(['IC','IA'][col])
        sign=1 if col==0 else np.sign(origin[:,1])
        contrast=sign*(later[:,i,col]-later[:,j,col])
        opened=active[:,i]|active[:,j]
        moved=(later[:,i,0]<0)|(later[:,j,0]<0)
        print(tag,'signed +256 difference by status, n, contribution on full denominator, conditional mean')
        for key,mask in [('either bilateral',opened),('neither bilateral',~opened),
                         ('negative A in either',moved),('A>=0 both',~moved),
                         ('near prefix Z',meta['near']),('outside',~meta['near'])]:
            print(key,mask.sum(),(contrast*mask).mean(),contrast[mask].mean() if mask.any() else '-')
    if kind=='main':
        for checkpoint,w in [(END,q['warm'][:,:,0]),(LAST,q['late'][:,-1])]:
            y=(sides(w)==0).astype(float)
            for a,b in [('A','N'),('C','N'),('A','C'),('A','KC'),('KR','KC')]:
                estimate(str(checkpoint)+' '+a+'−'+b,y[:,names.index(a)]-y[:,names.index(b)])


def gauges():
    g=load('gauge')
    q=load('main')
    ix=np.searchsorted(q['seed'],g['seed'])
    y=(sides(g['late'][:,-1])==0).astype(float)
    base=(sides(g['ref'][:,-1,::-1])==0).astype(float)
    print('Function-preserving transfers vs same recipient, selected aligned n',len(ix))
    for j,tag in enumerate(['S','N']):
        for role in ['C','G','clipG']:
            diff=y[:,ROLES.index(role),j]-base[:,j]
            estimate(tag+' receives '+role,diff)
            print('gains/losses',(diff>0).sum(),(diff<0).sum())
        estimate(tag+' receives C vs G',y[:,1,j]-y[:,5,j])


def covariance():
    q=load('main')
    e=load('event')
    n=len(e['seed'])
    for t,main,tests in [(END,q['warm'][:n,:,0],e['warm'][:,:,0]),
                         (LAST,q['late'][:n,-1],e['late'][:,-1])]:
        y=(sides(main)==0).astype(float)
        event,left,right,sham=(sides(tests)==0).astype(float).T
        coin=y[:,NAMES.index('Coin')]
        estimate(str(t)+' Coin−mean(Zero,Full)',coin-(left+right)*.5)
        estimate(str(t)+' Event−mean(Zero,Full)',event-(left+right)*.5)
        estimate(str(t)+' Round−S',sham-y[:,NAMES.index('S')])


def certify(w,meta,name,check=False):
    """Use the signed weights and two thresholds. Score the resulting rule against exact support."""
    n=len(w)
    k,p=meta['k'][:n],meta['p'][:n,None]
    i=np.arange(n)
    flat=w.reshape(n,-1,10)
    A,B0=p*flat[i,:,1-k],p*flat[i,:,k]
    D=p*(flat[i,:,9-k]-flat[i,:,7-k])
    E=p*(flat[i,:,8+k]-flat[i,:,6+k])
    K,C=flat[i,:,2+3*k],flat[i,:,3+k]
    r,J=flat[i,:,5-3*k],flat[i,:,4-k]
    sign=sides(flat)
    # Oriented positive first input. An opposing weak readout cannot take over
    # if its gate opens later and its asymptotic slope is strictly smaller.
    assert (A!=0).all() and (B0!=0).all()
    tk=-K-C*A/B0
    tj=-r-J*B0/A
    dominant=(B0>0)&(E<0)
    two=dominant&(A<0)&(D>0)
    same=dominant&(A>0)&(D<0)
    weaker=dominant&(A>0)&(D>0)&(A*D < -B0*E)&(tj>=tk)
    trapped=dominant&(A<0)&(D<0)
    certified=two|same|weaker|trapped
    simple=np.where((A<0)&(D>0),0,p)
    assert np.array_equal(sign[certified],simple[certified])
    print(name,'n, both, simple misses, certificates [both, aligned, weaker, trapped, other]',
          sign.size,(sign==0).sum(),(simple!=sign).sum(),
          [int(mask.sum()) for mask in (two,same,weaker,trapped,~certified)])
    if check:
        tau=np.where(same,np.minimum(tj,tk),tk)
        mass=.5+np.arctan(tau)/(2*np.pi)
        pos=np.maximum(0,np.arctan(-K)-np.arctan(-J*B0/A))
        neg=np.maximum(0,np.arctan(C*A/B0)-np.arctan(r))
        mass[trapped]=((pos+neg)/(2*np.pi))[trapped]
        errors=[]
        for row,col in zip(*np.where(certified&~two)):
            exact=geometry(flat[row,col])[1][1]
            errors.append(abs(mass[row,col]-exact))
        assert max(errors)<1e-12
        print('one-sided tie checks/max error/median tie mass',
              len(errors),max(errors),np.median(mass[certified&~two]))
        if weaker.any():
            print('weak opposite readout min threshold lag, max slope ratio',
                  (tj-tk)[weaker].min(),(-A*D/(B0*E))[weaker].max())
        for tag in ('N','S','T','I','IA','IC','IAC','Hi','Lo','A','C'):
            if flat.shape[1]==1 and tag!='N':
                break
            col=NAMES.index(tag)
            print(tag,*[int(mask[:,col].sum()) for mask in (two,same,weaker,trapped,~certified)])
    return (simple!=sign).sum()


def certificates():
    q=load('main')
    allmeta=load('prefix')
    meta=cohort(allmeta,'main')
    print('Diagnostic at fixed k,p from 8192. Predict both iff p*a_j<0 and p*d_j>0; otherwise sole p.')
    certify(meta['duo'][:len(q['seed']),0,None,0],meta,'cut',True)
    certify(q['warm'][:,:,0],meta,'16384',True)
    certify(q['late'][:,-1,:len(NAMES)],meta,'32768',True)
    certify(q['snaps'][:,:-1],meta,'other warm snapshots')
    certify(q['late'][:,:-1,:len(NAMES)],meta,'other restored snapshots')
    certify(q['late'][:,:,len(NAMES):],meta,'all restored swaps')
    for tag in ('alt','low','high','bilateral','ordinary'):
        data=load(tag)
        m=cohort(allmeta,tag)
        certify(np.concatenate([data['snaps'],data['late']],axis=1),m,tag)
    certify(load('follow')['w'],meta,'follow')
    g=load('gauge')
    ix=np.searchsorted(meta['seed'],g['seed'])
    certify(g['late'],select(meta,ix),'gauge transfer')
    e=load('event')
    certify(np.concatenate([e['warm'][:,None,:,0],e['late']],axis=1),meta,'event')


if __name__=='__main__':
    print('Exploratory follow-up to frozen results. Outcome-selected comparisons are descriptive.')
    p=cohort(load('prefix'),'main')
    f=load('predictions')
    for k in ('main','alt'):
        drift(p,f,load(k),k)
    gauges()
    covariance()
    certificates()
