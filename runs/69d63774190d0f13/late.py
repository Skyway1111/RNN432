"""Final 8192 updates at the ordinary LR floor. Keep the original clock in the rate table."""
from arms import *
from pack import parts
from measure import evaluate,panel,METRICS
from recount import logits,direct
from report import intervals

CUT,END=1040384,1048576
LATE=('N','K','B','F','E','P','D')

def clock(c,start):
    t=np.arange(len(c.rates),dtype=float)+start
    lr=rate(t)
    values=np.stack((1-lr*.001,lr/(1-.9**(t+1)),1/np.sqrt(1-.999**(t+1))),1)
    c.rates.copy_(gpu(values))
    c.t.zero_()

def pilot():
    n=3
    c=Trainer(n)
    a=Trainer(n)
    s=read('dev0_131072')['s'][:n]
    c.reset(s,0,DEV+740)
    clock(c,131072)
    c.advance(64)
    a.reset(s,131072,DEV+740)
    a.advance(64)
    np.testing.assert_array_equal(c.state(),a.state())
    clock(c,524288)
    assert c.rates[:,1].min()==c.rates[:,1].max()
    f=Fork(n,LATE)
    clock(f,CUT)
    out=f.run(s,0,DEV+741,(0,128))
    c.reset(s,0,DEV+741)
    c.advance(128)
    np.testing.assert_array_equal(c.state()[:,0,0],out['w'][:,-1,0])
    print('late base vs shifted clock and held rate, 7-arm equality checked')
    usage()

def run(k):
    c=Trainer(GROUP)
    s=read(f'base{k}_131072')['s']
    c.reset(s,0,5477770+k)
    pos=131072
    tic=monotonic()
    mid=[]
    for t in (262144,524288,786432,CUT):
        clock(c,pos)
        c.advance(t-pos)
        assert c.t.item()==t-pos
        mid.append(c.w[:,0].cpu().numpy())
        print('late native',k,t,monotonic()-tic)
        pos=t
    state=c.state()[:,0]
    f=Fork(GROUP,LATE)
    clock(f,CUT)
    z=f.run(state,0,5477775+k)
    save('late'+str(k),state=state,mid=np.stack(mid,1),**z)
    print('late elapsed',k,monotonic()-tic,'nonfinite',np.sum(~np.isfinite(z['w'])))
    usage()

def tally(k):
    z=read('late'+str(k))
    j,s=address(z['state'][:,0].astype(float))
    vals=[]
    err=0.
    count=0
    for r,row in enumerate(z['w']):
        x=panel([5477779,GROUP*k+r])
        v=evaluate(row[-1],x,8192)
        vals.append(v)
        base=logits(row[-1,0],x).argmax(1)[:8192]
        for a in range(len(LATE)):
            d=logits(row[-1,a],x)
            got=direct(x,d,8192,base,row[-1,a])
            np.testing.assert_allclose(got,v[a],atol=1e-8,rtol=1e-8)
            err=max(err,np.max(abs(got-v[a])/(1+abs(got))))
            count+=1
    w=z.pop('w')
    z.update(parts(w,j))
    save(f'latetally{k}',val=np.stack(vals),high=s>=100,j=j,end=w[:,-1,:2],**z)
    print('late independent counts',count,'max scaled',err)

def package(n):
    obs=[read(f'latetally{k}') for k in range(n)]
    z={k:np.concatenate([r[k] for r in obs]) for k in obs[0]}
    z.update(arms=LATE,metrics=METRICS,ids=START+np.arange(n*GROUP))
    dst=HERE/'late.npz'
    if dst.exists():
        with np.load(dst) as f:
            for k,v in z.items():np.testing.assert_array_equal(v,f[k],err_msg=k)
    else:np.savez_compressed(dst,**z)
    print('verified',dst.name,dst.stat().st_size,digest(*z.values()))

def show():
    with np.load(HERE/'late.npz') as f:z=dict(f)
    hi=z['high']
    arms=list(z['arms'])
    ix=arms.index
    def V(k,m):
        return z['val'][:,ix(k),METRICS.index(m)]
    def gap(k):
        return z['s'][:,-1,0]-z['s'][:,-1,ix(k)]
    def H(x):return x[hi].mean()
    growth=z['s'][:,-1,0]-z['s'][:,0,0]
    g=z['means'][:,-1,:]
    near=np.divide(g[:,0]+g[:,1],g[:,:3].sum(1),out=np.zeros(len(g)),where=g[:,:3].sum(1)!=0)
    far=V('N','far2')/V('N','L2')
    movement=V('K','hit')-V('N','hit')
    terms=[('N gain',growth,0),('N-K',gap('K'),2),('N-E',gap('E'),0),
           ('N-B less .70(N-K)',gap('B')-.7*gap('K'),0),('.20(N-K) less N-F',.2*gap('K')-gap('F'),0),
           ('near',near,.95),('far',far,.95),('K-N iid',movement,-.005),('N-K iid',-movement,-.005)]
    print('\nTERMINAL',len(hi),'high',hi.sum(),'zero H gradient',sum(g[hi,:3].sum(1)==0))
    intervals([(*r,'high') for r in terms]+[('pooled veto minus .5 variance',V('N','veto')-.5*V('N','var'),0,'all')],hi,START+7904)
    n=V('N','veto').sum()
    print('pooled veto',n/V('N','var').sum(),'mean learner',np.mean(V('N','veto')/V('N','var')),
          'median learner',np.median(V('N','veto')/V('N','var')),'top 5 veto share',np.sort(V('N','veto'))[-5:].sum()/n)
    print('mean growth of high, p0,10,50,90,100, npositive',H(growth),np.quantile(growth[hi],[0,.1,.5,.9,1]),sum(growth[hi]>0))
    print('high gradient means, state contributions, mean O9 first 5 pressure, inherited')
    print(g[hi].mean(0)/8192,z['path'][hi,-1].mean(0))
    for tag,mask in (('high',hi),('low',~hi)):
        print(tag,'S onset',z['s'][mask,0,0].mean(),'arm | S gain dS logRMS hit CE Hhit Ihit Hlast Y D flip wrong')
        for k in arms:
            y=z['s'][:,-1,ix(k)]
            items=[y,y-z['s'][:,0,0],-gap(k),.5*np.log(V(k,'L2'))]+[V(k,x) for x in ('hit','ce','Hhit','Ihit','Hlast','Y','D','flip','wrong')]
            print(k,*[round(x[mask].mean(),7) for x in items])

if __name__=='__main__':
    mode,*args=sys.argv[1:]
    if mode=='pilot':pilot()
    elif mode=='train':run(int(args[0]))
    elif mode=='tally':tally(int(args[0]))
    elif mode=='pack':package(int(args[0]))
    elif mode=='show':show()
    else:raise ValueError(mode)
