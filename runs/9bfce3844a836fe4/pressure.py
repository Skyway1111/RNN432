"""Signed prediction from filtering a single common gradient shock through Adam momentum."""
from archive import *
from report import estimate, oriented

BETA=.9
HORIZONS=[64,256,512,1024]


def impulse(h,d,T):
    x=np.zeros_like(h)
    y=-d*(1-BETA)
    integral=np.empty((T-1,len(h)))
    for t in range(1,T):
        integral[t-1]=-(1-BETA**t)*h*y
        x,y=y,(1+BETA-(1-BETA)*h*d)*y-BETA*x
    return (1-BETA**np.arange(T-1,0,-1))@np.cumsum(integral,axis=0)


def covariance(h,d,T):
    """Independent recursion: K,m,unrestored displacement,unrestored m."""
    b=BETA
    a=h*(1-b)
    M=np.array([[1-d*a,-d*b,0,0],[a,b,0,0],[0,0,1,b],[0,0,0,b]])
    L=(1-b)*np.array([-d,1,1,1])
    c=np.zeros((4,4))
    total=y=0
    for _ in range(T):
        y=b*y-(1-b)*h*c[0,2]
        total+=y
        c=M@c@M.T+np.outer(L,L)
    return total


def predict(meta,f):
    n=len(f['seed'])
    np.testing.assert_array_equal(f['seed'],meta['seed'][:n])
    ix=np.arange(n)
    k,p=meta['k'][:n],meta['p'][:n]
    w,_,v=meta['duo'][:n,0].transpose(1,0,2)
    A=p*w[ix,1-k]
    B0=p*w[ix,k]
    C=w[ix,3+k]
    h=abs(w[ix,k]*(w[ix,8+k]-w[ix,6+k]))/(16*np.sqrt(np.pi))
    lr=.04/np.sqrt(2)*.5*.01**(2*CUT/2**20)
    d=lr/(np.sqrt(v/(1-.999**CUT))+1e-8)
    dK=d[ix,2+3*k]
    base=(A>0)*d[ix,1-k]*d[ix,3+k]*.5*f['cov'][:,0]/B0**2
    amplitude=base[:,None]*np.column_stack([A,abs(C)])
    steady=(1-BETA**2)/(1-BETA**2+BETA*dK*h)
    weighted=np.stack([impulse(h,dK,t) for t in HORIZONS],axis=1)
    for j,T in enumerate(HORIZONS):
        ref=np.array([covariance(a,b,T) for a,b in zip(h[:8],dK[:8])])
        np.testing.assert_allclose(weighted[:8,j],ref,rtol=1e-12,atol=1e-12)
    forecast=weighted[:,:,None]*amplitude[:,None]
    direct=amplitude[:,None]*(np.array(HORIZONS)[None,:,None]-1)
    return dict(seed=f['seed'],forecast=forecast,direct=direct,steady=direct*steady[:,None,None],gain=steady)


def report_pressure():
    m=cohort(load('prefix'),'main')
    v=predict(m,load('predictions'))
    print('absolute signed forecasts, digest',digest(*v.values()))
    for kind in ('main','alt'):
        q=load(kind)
        names=arms_for(kind)
        n=len(q['seed'])
        meta=select(m,slice(n))
        c0=oriented(meta['duo'][:,0,None,0],meta)[:,0,1]
        print(kind,'n',n)
        for i,t in enumerate(HORIZONS):
            g=oriented(q['snaps'][:,i],meta)
            assert t==TIMES[i]-CUT
            for col,site in enumerate(('A','C')):
                obs=g[:,names.index('I'),col]-g[:,names.index(('IC','IA')[col]),col]
                if col:
                    obs*=np.sign(c0)
                pred=v['forecast'][:n,i,col]
                direct=v['direct'][:n,i,col]
                steady=v['steady'][:n,i,col]
                print(site,t,'obs, predicted, no momentum, stationary',obs.mean(),pred.mean(),direct.mean(),steady.mean())
                estimate('signed observed / predicted',obs,pred)
                if t==256:
                    print('sensitivity, untrimmed median, clipped to ±.1 mean, positive fraction',
                          np.median(obs),np.clip(obs,-.1,.1).mean(),(obs>0).mean())
                    for name,b in [('zero',0.),('no momentum',direct),('stationary',steady),('fitted constant',obs.mean())]:
                        estimate('MSE gain vs '+name,(obs-b)**2-(obs-pred)**2)
                    print('predicted quartile means (forecast, observed)',
                          [(round(pred[v].mean(),6),round(obs[v].mean(),6)) for v in np.array_split(np.argsort(pred),4)])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['freeze','report'])
    args=parser.parse_args()
    if args.mode=='freeze':
        v=predict(cohort(dict(np.load(TMP/'panel.npz')),'main'),load('predictions'))
        print('independent impulse vs state covariance checks 8 cases x 4 horizons')
        print('gains',np.quantile(v['gain'],[0,.25,.5,.75,1]))
        for term in ('forecast','direct','steady'):
            print(term,HORIZONS,v[term].mean(0))
        print('pressure hash',digest(*v.values()))
    else:
        report_pressure()
