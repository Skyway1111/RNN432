"""Use information available only after reaching the actual release as a harder control."""
from report import *
from scipy.optimize import minimize
from scipy.special import expit

F=[f'f{h}' for h in FIXED]
A=[f'd{h}' for h in SHIFTS]
KEYS=F+A


def archived():
    def join(name):
        data=[load(f) for f in sorted(TMP.glob(name+'[0-9]*.npz'))]
        return {k:np.concatenate([x[k] for x in data]) for k in data[0]}
    paths=join('event')
    adaptive=join('win')
    assert len(paths['seed'])==len(adaptive['seed'])==48
    np.testing.assert_array_equal(paths['seed'],adaptive['seed'])
    old=stack(list(seeds_dev(48)))
    np.testing.assert_array_equal(old['seed'],paths['seed'])
    picks=[1+EARLY.index(i) for i in FIXED]
    true=np.concatenate([paths['w'][:,picks],adaptive['late'][:,:len(SHIFTS)]],1)
    both=point(true)[...,0]==0
    np.testing.assert_array_equal(both,np.concatenate([paths['win'][:,picks],adaptive['win'][:,:len(SHIFTS)]],1))
    cuts=np.tile(FIXED,(len(both),1))
    hold=np.column_stack([cuts,np.maximum(0,adaptive['h'][:,None]+SHIFTS)])
    trace=np.concatenate([paths['state'][:,None,0],paths['trace']],axis=1)
    release=trace[np.arange(len(hold))[:,None],hold]
    store(HERE/'monitor_dev.npz',dict(seed=paths['seed'],p=old['p'],j=old['j'],release=release,win=both))


def predictors(panel,w):
    a,d,b,e=role(w,panel)
    j=panel['j'];k=1-j
    c,l,u,r=(w[np.arange(len(w)),:,site] for site in (2+2*k+j,2+3*j,2+2*j+k,2+3*k))
    return {'D':d,'A':a,'C':c,'L':l,'J':u,'K':r,'B':b,'E':e,
            'rho':-c*a/b,'relative gain':a*d/(b*e),'weak gain':a*d,
            'log abs(A)':np.log(abs(a)+1e-30),'log abs(C)':np.log(abs(c)+1e-30)}


def matrix(rows):
    return np.column_stack([x.ravel() for x in rows.values()])


def stump(x,y):
    order=np.argsort(x)
    v=x[order]
    signs=np.where(y[order],1,-1)
    margin=np.r_[0,np.cumsum(signs)]
    score=np.abs(margin-.5*margin[-1])
    score[1:-1][np.diff(v)==0]=-1
    k=score.argmax()
    threshold=-np.inf if k==0 else np.inf if k==len(v) else (v[k-1]+v[k])/2
    return threshold,bool(margin[k]>=.5*margin[-1])


def fit(dev):
    inputs=predictors(dev,dev['release'])
    y=dev['win'].ravel()
    X=matrix(inputs)
    scaled=(X-X.mean(0))/X.std(0)
    scaled=np.c_[scaled,np.ones(len(X))]
    def loss(beta):
        z=scaled@beta
        return (np.logaddexp(0,z)-y*z).sum()+.5*beta@beta,scaled.T@(expit(z)-y)+beta
    beta=minimize(loss,np.zeros(scaled.shape[1]),method='BFGS',jac=True).x
    cuts={k:stump(x.ravel(),y) for k,x in inputs.items()}
    def apply(panel,w):
        fields=predictors(panel,w)
        z=(matrix(fields)-X.mean(0))/X.std(0)
        controls={k:((fields[k]<threshold)==s) for k,(threshold,s) in cuts.items()}
        controls['logistic']=(np.c_[z,np.ones(len(z))]@beta>=0).reshape(w.shape[:2])
        return controls
    return apply,cuts


def report_control():
    dev=load(HERE/'monitor_dev.npz')
    rules,cuts=fit(dev)
    print('Release-state controls. Calibrated on 48 old T × 14, exact warm outcomes. Uses later information.')
    print('threshold and vote if less',cuts)
    print('dev hits',[(k,(x==dev['win']).mean()) for k,x in rules(dev,dev['release']).items()])
    p,e,fc=agenda(HERE)
    q=load(HERE/'event.npz')
    ix=np.flatnonzero(e['t']<=WARM-512)
    ids=[NAMES.index(k) for k in KEYS]
    panel={k:v[ix] for k,v in p.items()}
    w=q['release'][ix][:,ids]
    y=point(q['warm'][ix][:,ids])[...,0]==0
    controls=rules(panel,w)
    controls['actual strict support']=point(w)[...,0]==0
    controls['blind 5D']=fc['win'][ix,0][:,ids]
    controls['duration96']=q['hold'][ix][:,ids]>=96
    for title,keys in [('fixed',F),('adaptive',A),('±12',['d-12','d12'])]:
        ind=[KEYS.index(k) for k in keys]
        hits={k:(x[:,ind]==y[:,ind]).mean(1) for k,x in controls.items()}
        group(title+' at release',hits)
        group('5D minus simple monitors',{k:hits['blind 5D']-hits[k] for k in ('D','rho','A','C','logistic')})


if __name__=='__main__':
    if sys.argv[1:]==['archive']: archived()
    else: report_control()
