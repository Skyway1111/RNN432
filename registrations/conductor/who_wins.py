from which_gate import *
from functools import lru_cache

@lru_cache(None)
def sample(n):
    ids=np.random.default_rng(881603).integers(n,size=(20000,n))
    count=np.zeros_like(ids,dtype=float)
    np.add.at(count,(np.arange(20000)[:,None],ids),1./n)
    return np.vstack([np.full(n,1./n),count])
def estimate(v):
    v=np.asarray(v,float)
    return sample(len(v))@v.reshape(len(v),-1)
def means(v):
    return estimate(v).mean(1)
def band(x):
    return np.r_[x[0],np.quantile(x[1:],[.025,.975])]
def fmt(x):
    v=band(x);return '%.5f [%.5f, %.5f]'%tuple(v)
def rate(x,y):
    return means(x)/means(y)
class Judge:
    def __init__(self):
        self.check=[]
    def test(self,name,y,lo=-np.inf,hi=np.inf):
        point,a,b=band(y)
        assert np.isfinite([point,a,b]).all()
        ok=lo<a and b<hi
        print('ok' if ok else 'MISS',name,fmt(y),'vs',(lo,hi))
        self.check.append(ok)
    def tally(self):
        print('passed',sum(self.check),'of',len(self.check))
def score(c,p):
    h=p.reshape(len(p),*(1,)*(c.ndim-1),2)
    return 1.*(c==h[...,0])-1.*(c==h[...,1])
def lift(d):return .5*(d[...,1::2]-d[...,2::2])
def lookup(v,idx):
    return np.where(idx>=0,np.take_along_axis(v,idx[...,None],axis=-1)[...,0],np.inf)
def summary(A,ages):
    assert len(ages)==A['c'].shape[1]
    c=A['c'][...,0]
    v=A['c'][...,4]
    e=lookup(A['e'],c)
    b=lookup(A['beta'],c)
    d=score(c,A['pair'])
    L=lift(d)
    p=A['p']
    print('no eligible, less than two eligible',int((p==0).sum()),int((p<2).sum()))
    print('ages, signed lifts, N acc, CE, e, b, e<.10, b>.5 & e<.10, agreement veto')
    for j,u in enumerate(ages):
        ok=e[:,j,0]<.10
        print(u,L[:,j].mean(0).round(4),np.round([np.mean(z[:,j,0]) for z in (A['acc'],A['ce'],e,b)]+[ok.mean(),(ok&(b[:,j,0]>.5)).mean(),(v[:,j,0]==c[:,j,0]).mean()],4))
    print('last',groups[:c.shape[-1]])
    print('acc',A['acc'][:,-1].mean(0).round(4),'loss',A['ce'][:,-1].mean(0).round(4))
    print('e',e[:,-1].mean(0).round(4),'b',b[:,-1].mean(0).round(4))
    print('j,k', (d[:,-1]==1).sum(0),(d[:,-1]==-1).sum(0))
    print('plus wins, minus wins, no change in d',(L[:,-1]>0).sum(0),(L[:,-1]<0).sum(0),(L[:,-1]==0).sum(0))
    print('ident changes',(c[:,-1,1::2]!=c[:,-1,2::2]).sum(0))
    return c[:,-1],d[:,-1],e[:,-1],b[:,-1],v[:,-1]
def main_scores(A,F,times,long=False,short=None):
    J=Judge();test=J.test;n=len(A['pair'])
    p=A['pair'];np.testing.assert_array_equal(p,F['pair'])
    c,d,e,b,v=summary(A,times)
    ok=(e<.10)&(b>.5)
    L=lift(d)
    avg=estimate(L)
    if not long:
        test('P',avg[:,0],.30)
        test('S',avg[:,1],-.22,.22)
        test('A',avg[:,2],.15)
        test('R',avg[:,3],hi=-.12)
        test('P-S',avg[:,0]-avg[:,1],.23)
        test('G identity change',means(c[:,9]!=c[:,10]),.25)
    else:
        test('long P',avg[:,0],.25)
        test('long P-S',avg[:,0]-avg[:,1],.20)
        test('P good',means(lift(d*ok)[:,0]),.08)
        test('N good',means(ok[:,0]),.42)
        j=TAPS.index(2048)
        pred=short['c'][:,j,0,1]
        test('N leverage 2048 identity',means((pred==c[:,0])&(c[:,0]>=0)),.52)
        early=lookup(short['e'][:,j,0],c[:,0])
        test('N e2048<.10',means(early<.1),hi=.40)
        for k,t in enumerate(TAPS[:11]):
            y=short['c'][:,k]
            print('measured',t,'N matched',((y[:,0]==c[:,0,None])&(c[:,0,None]>=0)).mean(0).round(4))
    test('P low e',means(lift(d*(e<.1))[:,0]),.15)
    test('P veto',means(lift(score(v,p))[:,0]),.10)
    for j,tag in enumerate('PSARG'[:L.shape[1]]):
        print('lift',tag,fmt(avg[:,j]),'no. j+,k+,j-,k-',*[int((d[:,i]==a).sum()) for i in [2*j+1,2*j+2] for a in [1,-1]])
    rows,cols=c.shape
    hit=lambda z:(z==c)&(c>=0)
    pred=F['c'][:,-1,:cols,1];core=hit(pred)
    first=hit(F['start'][:,2,None]);fixed=hit(pred[:,:1])
    estim=lift(score(pred,p))
    err=np.abs(L-estim)
    rival=np.abs(L-estim[np.arange(n)^1])
    if not long:
        test('N match',means(core[:,0]),.40)
        test('vs init input',means(1.*core[:,0]-first[:,0]),.13)
        test('pooled match',means(core),.38)
        test('vs N repeated',means(1.*core-fixed),.05)
        test('lift MAE ratio',rate(err,rival),hi=.93)
    print('initial input',fmt(means(first[:,0])),'fixed N',fmt(means(fixed)),'base specificity clustered by pair',fmt(rate(err.reshape(n//2,-1),rival.reshape(n//2,-1))))
    print('lift MAE',fmt(means(err)),'adjacent',fmt(means(rival)),'LOO arm mean',fmt(means(abs(L-(L.sum(0)-L)/(n-1)))),'zero',fmt(means(abs(L))))
    print('per arm hit',core.mean(0).round(4),'lift mean predicted',estim.mean(0).round(4))
    print('iid N leverage',fmt(means(hit(F['c'][:,-1,-1:,1])[:,0])))
    print('forecast, method, N identity, all identity, lift MAE, excess identity vs leverage-4096')
    for k,t in enumerate((2048,3072,4096)):
        for q,name in enumerate(SIGNALS):
            z=F['c'][:,k,:cols,q]
            u=hit(z)
            print(t,name,*(fmt(a) for a in [means(u[:,0]),means(u),means(abs(lift(score(z,p))-L)),means(1.*u-core)]))
    for k,t in enumerate(times):
        if t not in (2048,3072,4096,16384,65536):continue
        y=A['c'][:,k,:,0]
        z=hit(F['c'][:,-1,:cols,1]) if t==times[-1] else ((y==pred)&(y>=0))
        print('growth',t,'forecast 4096 vs observed increment',fmt(means(z)), 'observed leverage vs last increment',fmt(means(hit(A['c'][:,k,:,1]))))
    J.tally()
def read(mode):
    return gather([dict(np.load(REPORT/f'{s}-{mode}.npz')) for s in TEST])
def dev():
    A=[];F=[]
    for s in range(828000,828008):
        cells=[dict(np.load(folder/f'{s}-{arm}-8192-2048-1.0-1.npz')) for arm in groups]
        w=np.stack([a['states'][:,0] for a in cells],axis=1)
        a=traj(w,X);a['pair']=cells[0]['pair']
        A.append(a)
        # Exercise the score calculations with a historical identity predictor.
        f=dict(pair=a['pair'],c=np.concatenate([a['c'][:3],a['c'][:3,:1]],axis=1),start=a['c'][0,0])
        F.append(f)
    print('DEV ONLY — true early weights as proxy')
    main_scores(gather(A),gather(F),[1024,2048,4096,8192])
if __name__=='__main__':
    if sys.argv[1]=='dev':dev()
    else:
        long=sys.argv[1]=='B';f=read('F');a=read('A')
        main_scores(read('B') if long else a,f,TAPS[11:] if long else TAPS[:11],long,a)
