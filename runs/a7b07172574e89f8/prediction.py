"""Blind forecasts against constant, static and fitted alternatives."""
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp

from jobs import CLOCK,MODES,PRIMARY,H,columns,DRAWS
from base import *
from theory import qpair,impulses
from metrics import *

TARGET=('sustained','route','ordinal','Y','L-first','D-first')
WIDTH=(2,4,6,2,2,2)
INDEX={name:i for i,name in enumerate(CLOCK)}

def labels(c):
    route=c[...,0].astype(int)
    ordinal=np.searchsorted([1,4,8,16,H],c[...,4])
    return ((c[...,3]<=H).astype(int),route,ordinal,c[...,7].astype(int),
            (route==1).astype(int),(route==2).astype(int))

def probabilities(c):
    return [np.eye(k)[y].mean(1) for k,y in zip(WIDTH,labels(c))]

def brier(f,q):
    return np.sum(f*f+q*(1-2*f),axis=1)/(2 if f.shape[1]==2 else 1)

def point(c):
    return np.median(c[:,:,3],1)

def fitted(base,obs):
    """Five folds by start; real future labels only on the training folds."""
    s=base['z'][base['take']]
    t=base['t'][base['take']]
    w,m,v=s.transpose(1,2,0)
    q,u=qpair(w[L])
    y,z=impulses(s,t)
    # In the continuum with constant v and L>=0, D²-2*rho*(1-L)² is conserved.
    rho=(np.sqrt(v[L])+1e-8)/(np.sqrt(v[D])+1e-8)
    conserved=w[D]**2-2*rho*(1-w[L])**2
    features=np.column_stack([t,w.T,(m/(np.sqrt(v)+1e-8)).T,np.log(v.T+1e-20),
                              np.log(-w[A]),np.log(-w[D]),q,u,np.log(rho),
                              y[:,[A,L,D]],z[:,[A,L,D]],np.arcsinh(conserved)])
    short=np.column_stack([t,w[L],w[D],np.log(-w[A]),np.log(-w[D]),w[C]])
    true=probabilities(obs['clock'])
    lag=obs['clock'][:,:,3]
    N=len(t)
    # Sort-contiguous cohorts never see another suffix of their held seed in fitting.
    for name,x in [('nneigh12',features),('nneigh12short',short),('ridge',features),('ridgeshort',short)]:
        fp=[np.empty_like(q) for q in true]
        time=np.empty(N)
        for h in range(5):
            v=np.arange(N)%5==h
            mu=x[~v].mean(0)
            sd=np.maximum(x[~v].std(0),1e-10)
            X=(x-mu)/sd
            if name.startswith('nneigh'):
                dist=np.sum((X[v,None]-X[None,~v])**2,axis=2)
                ids=np.argsort(dist)[:,:12]
                for j,r in enumerate(true):
                    fp[j][v]=r[~v][ids].mean(1)
                time[v]=np.median(lag[~v][ids],axis=(1,2))
            else:
                X=np.column_stack([np.ones(len(X)),X])
                mat=X[~v]
                penalty=np.diag([.0001]+[1.]*(X.shape[1]-1))
                for j,r in enumerate(true):
                    def loss(w):
                        W=w.reshape(mat.shape[1],-1)
                        a=mat@W
                        value=(logsumexp(a,axis=1)-np.sum(a*r[~v],1)).sum()+.5*np.sum(W*(penalty@W))
                        grad=mat.T@(softmax(a,axis=1)-r[~v])+penalty@W
                        return value,grad.ravel()
                    fit=minimize(loss,np.zeros(mat.shape[1]*r.shape[1]),jac=True,method='L-BFGS-B',
                                 options={'maxiter':300})
                    fp[j][v]=softmax(X[v]@fit.x.reshape(mat.shape[1],-1),axis=1)
                    if not fit.success:
                        print(name,j,h,'fit diagnostic',fit.message)
                        # Numerical sensitivity only. Keep the locked prediction above.
                        retry=minimize(loss,fit.x,jac=True,method='L-BFGS-B',
                                       options={'maxiter':2500,'ftol':1e-11})
                        alt=softmax(X[v]@retry.x.reshape(mat.shape[1],-1),axis=1)
                        print('convergence check, success, iterations, max probability change, fold Brier shift',
                              retry.success,retry.nit,abs(alt-fp[j][v]).max(),
                              (brier(alt,r[v])-brier(fp[j][v],r[v])).mean())
                beta=np.linalg.solve(mat.T@mat+penalty,mat.T@lag[~v].mean(1))
                time[v]=np.clip(X[v]@beta,0,H+1)
        yield name,fp,time
    # Most optimistic single-feature stump from the entire data. No held-out claim.
    best=np.repeat(np.inf,len(WIDTH))
    stump=[None]*len(WIDTH)
    indices=np.zeros(len(WIDTH),dtype=int)
    for i in range(features.shape[1]):
        order=np.argsort(features[:,i])
        for j,r in enumerate(true):
            sums=np.cumsum(r[order],0)
            size=np.arange(1,N)[:,None]
            left=sums[:-1]/size
            right=(sums[-1]-sums[:-1])/(N-size)
            obj=np.sum(left**2*size+right**2*(N-size),1)
            cut=np.argmax(obj)
            if -obj[cut]<best[j]:
                best[j]=-obj[cut]
                indices[j]=i
                stump[j]=np.empty_like(r)
                stump[j][order[:cut+1]]=left[cut]
                stump[j][order[cut+1:]]=right[cut]
    print('optimistic stump feature indices',indices)
    yield 'optimisticStump',stump,np.repeat(np.median(lag),N)
    # Stratified oracle probabilities for each analytic binary partition.
    for name,flag in [('L>zero',w[L]>0),('L>star',w[L]>STAR),('D>−1',w[D]>-1),
                      ('saturated',(-w[D]>2*(1-w[L]))&(w[L]>STAR)),
                      ('invariant',(conserved>0)&(w[L]>STAR)),('Q impulse',z[:,L]>1),
                      ('D(L−1)',w[D]*(w[L]-1)<0)]:
        flag=flag.astype(int)
        risks=[q.copy() for q in true]
        time=lag[:,0].copy()
        for val in np.unique(flag):
            for j,r in enumerate(true):
                risks[j][flag==val]=r[flag==val].mean(0)
            time[flag==val]=np.median(lag[flag==val])
        yield name,risks,time

def score(base,obs,fc):
    np.testing.assert_array_equal(obs['seed'],fc['seed'])
    pop=Panel(obs['seed'])
    c=obs['clock']
    true=probabilities(c)
    times=c[:,:,3]
    print('\nP2 native paths',len(c),'x2. Clocks',CLOCK)
    print('Mean clocks sentinel H+1',c.mean((0,1)))
    npanel=Panel(np.repeat(obs['seed'],2))
    f=c.reshape(-1,len(CLOCK))
    good=f[:,3]<=H
    print('counts by route: 0 neither, 1 L, 2 D, 3 simultaneous')
    print('route | n | sustained | first sustain lag median | Y at sustain+63 | Y at H | exits | sustained D')
    for i in range(4):
        ok=f[:,0]==i
        active=ok&good
        print(i,ok.sum(),active.sum(),np.median(f[active,3]) if active.any() else '-',
              int(f[active,8].sum()),int(f[ok,7].sum()),int((f[active,20]<=H).sum()),int((f[ok,11]<=H).sum()))
        npanel.value('frequency route '+str(i),ok)
    npanel.value('sustained per future',good)
    npanel.value('rejected immediately',f[:,6]==1)
    npanel.value('both at H',f[:,7])
    r=npanel.value('first entrance sustained',f[:,3]==0)
    bound('P2 first entrance sustained',r,'<',.05)
    left=f[:,0]==1
    right=f[:,0]==2
    r=npanel.contrast('Y D-first minus L-first after 64 states',f[:,8],right&good,left&good)
    bound('P2 Y at completion gap',r,'>',.4)
    r=npanel.contrast('Y D-first minus L-first at H',f[:,7],right,left)
    bound('P2 Y late gap',r,'>',0.)
    npanel.value('Sustain but not both at H',good&(f[:,7]==0))
    npanel.value('Both at H without sustain',~good&(f[:,7]>0))
    npanel.value('ever lose positive D after a 64-state D>0 run',f[:,21]<=H,f[:,11]<=H)
    poles=np.repeat(base['p'][base['take']],2)
    complete=decisions(obs['w'][:,:,9].reshape(-1,8),poles)
    np.testing.assert_array_equal(f[good,8],complete[good,0])
    for key,valid in [('L-first',left&good),('D-first',right&good)]:
        print(key,'mean scores at 64th negative state',complete[valid].mean(0))
        minority(key+' at 64th negative',Panel(npanel.group[valid]),complete[valid])
    npanel.value('D positive earlier than sustained negative A',f[:,2]<f[:,3],good)
    npanel.value('L above 1 earlier than sustained negative A',f[:,1]<f[:,3],good)
    npanel.value('signs wrong for weak local formula at first L/D or earlier event',f[:,16]>0)
    npanel.value('large scale by first threshold or sustain',f[:,18]>0)
    quantiles('S entry count',f[:,5])
    quantiles('first sustained ordinal among attained',f[good,4])
    quantiles('first sustained time among attained',f[good,3])
    for j in (0,1,2,3):
        pop.value('two-suffix disagreement '+TARGET[j],labels(c)[j][:,0]!=labels(c)[j][:,1])
    baseline=[np.broadcast_to(q.mean(0),q.shape) for q in true]
    losses={}
    print('Forecast method, mean Brier scores for',TARGET,'then timing MAE')
    def add(name,risk,tm):
        b=np.stack([brier(x,y) for x,y in zip(risk,true)],axis=1)
        losses[name]=np.column_stack([b,np.mean(abs(times-tm[:,None]),axis=1)])
        print(name,losses[name].mean(0))
    add('pooled',baseline,np.full(len(c),np.median(times)))
    for mode,name in enumerate(MODES):
        sims=fc['c'][:,columns(mode)]
        add(name,probabilities(sims),point(sims))
    sims=fc['c'][:,columns(PRIMARY)]
    for n in (4,5,8):
        add('Q'+str(n),probabilities(sims[:,:n]),point(sims[:,:n]))
    for row in fitted(base,obs):
        add(*row)
    print('Q predictions vs observed probabilities')
    pred=probabilities(sims)
    for name,p,y in zip(TARGET,pred,true):
        print(name,p.mean(0),y.mean(0))
        if y.shape[1]==2:
            print('quintile risk, observed (equal-count bins, first draw index for ties)')
            for ix in np.array_split(np.argsort(p[:,1],kind='stable'),5):
                print(len(ix),p[ix,1].mean(),y[ix,1].mean())
    for j in range(4):
        pop.value('Q Brier '+TARGET[j],losses['Q'][:,j])
        gain=pop.value('gain over pooled '+TARGET[j],losses['pooled'][:,j]-losses['Q'][:,j])
        bound('P2 '+TARGET[j]+' Brier gain',gain,'>',[.06,.10,.06,.05][j])
    mae=pop.value('timing MAE',losses['Q'][:,-1])
    improve=pop.value('timing relative MAE gain',losses['pooled'][:,-1]-losses['Q'][:,-1],
                      den=losses['pooled'][:,-1])
    bound('P2 time MAE',mae,'<',2800)
    bound('P2 time improvement',improve,'>',.15)
    for name in ('noL','noD','eraseM','staleV','noOwn','noCross','polar','zeroRoot'):
        n=DRAWS[MODES.index(name)]
        d=losses[name]-losses['Q'+str(n)]
        r=pop.value('paired equal draws '+str(n)+' '+name+' minus Q route Brier',d[:,1])
        if name in ('noL','noD','eraseM'):
            bound('P2 '+name+' vs Q',r,'>',.02 if name=='eraseM' else .025)
        if name=='polar':
            bound('P2 absolute polar difference',abs(r),'<',.03)
        if name=='zeroRoot':
            l=base['z'][base['take'],0,L]
            pop.value('zero-root gain for initial L between roots',d[:,1],(l>STAR)&(l<0))
    for rival in ('ridge','ridgeshort','nneigh12','nneigh12short','optimisticStump','mean'):
        for j in (0,1,2,3,-1):
            pop.value(rival+' minus Q '+(TARGET[j] if j>=0 else 'timing'),losses[rival][:,j]-losses['Q'][:,j])
    print('Q route hard confusion rows observed')
    route=f[:,0].astype(int)
    guess=np.repeat(pred[1].argmax(1),2)
    print(np.bincount(4*route+guess,minlength=16).reshape(4,4))
    npanel.value('correct predicted route',route==guess)
    npanel.value('correct route among L or D',route==guess,left|right)
    hold=left|right
    orig=base['z'][base['take']]
    v=orig[:,2];w=orig[:,0]
    rho=(np.sqrt(v[:,L])+1e-8)/(np.sqrt(v[:,D])+1e-8)
    invariant=w[:,D]**2-2*rho*(1-w[:,L])**2
    for name,flag in [('L*',w[:,L]>STAR),('zero',w[:,L]>0),('sign of D(L−1)',w[:,D]*(w[:,L]-1)<0),
                      ('saturation',(-w[:,D]>2*(1-w[:,L]))&(w[:,L]>STAR)),
                      ('frozen ratio',(invariant>0)&(w[:,L]>STAR)),('Q conditional',pred[1][:,1]>pred[1][:,2])]:
        npanel.value('predict L vs D '+name,np.repeat(flag,2)==left,hold)
    for j in range(4):
        print('ordinal bins observed count by route',j,np.bincount(labels(c)[2].ravel()[route==j],minlength=6))
    ordinal=labels(c)[2].ravel()
    npanel.value('correct ordinal bin',np.repeat(pred[2].argmax(1),2)==ordinal)
    npanel.value('correct ordinal bin among attained',np.repeat(pred[2].argmax(1),2)==ordinal,good)
    op=sims[:,:,4]
    finite=np.where(op<=H,op,np.nan)
    g=np.array([np.median(r[np.isfinite(r)]) if np.isfinite(r).any() else np.nan for r in finite])
    mask=np.repeat(np.isfinite(g),2)&good
    npanel.value('any predicted attainment among real attainment',mask,good)
    npanel.value('median ordinal forecast within two given attained and any predicted',
                 abs(f[:,4]-np.repeat(g,2))<=2,mask)
    npanel.value('conditional ordinal MAE',np.nan_to_num(abs(f[:,4]-np.repeat(g,2))),mask)
    npanel.value('exact ordinal (rounded conditional median)',np.repeat(np.rint(g),2)==f[:,4],mask)
    actual_time=f[:,3]
    onsets=np.array([np.median(x[x<=H]) if np.any(x<=H) else np.nan for x in sims[:,:,3]])
    err=np.repeat(onsets,2)-actual_time
    npanel.value('time MAE conditional on attaining and predicted nonzero risk',np.nan_to_num(abs(err)),mask)
    npanel.value('signed timing bias conditional',np.nan_to_num(err),mask)
    npanel.value('within 1024 conditional',abs(err)<=1024,mask)
    npanel.value('within 1024 with absence a miss among actual attainments',
                 abs(np.repeat(point(sims),2)-actual_time)<=1024,good)
    print('chosen ordinal vs true (including nonattainment row and column last)')
    print(np.bincount(6*ordinal+np.repeat(pred[2].argmax(1),2),minlength=36).reshape(6,6))
