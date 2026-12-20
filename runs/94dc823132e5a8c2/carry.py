"""Does the first correction carry into the second via Adam's first moment?"""
import sys
from time import process_time
from design import gradient,labels,adam
from report import Stats
from common import *

AGE=32768
ARMS=('ordinary','m','v','both','mR','maO')
N=len(ARMS)
def treatments(one):
    # one is [arm, parameter/m/v, 432]. Only memories change at this point.
    a=np.repeat(one[None],N,axis=0)
    avg=one.mean(0)
    a[1,:,1]=avg[1]
    a[2,:,2]=avg[2]
    a[3,:,1:]=avg[1:]
    a[4,:,1,R]=avg[1,R]
    a[5,:,1]=avg[1]
    a[5,:,1,R]=one[:,1,R]
    np.testing.assert_array_equal(a[:,:,0],np.tile(one[:,0],(N,1,1)))
    return a

def project(z,start):
    direction=start[0]-start[1]
    return (z[...,0,:]-z[...,1,:])@direction/(direction@direction)

def meanstep(s,inputs,t):
    y=labels(inputs)
    g=np.stack([gradient(a[0],inputs,y) for a in s])
    return np.stack(adam(s.transpose(1,0,2),g,t),axis=1)

def estimate(i,initial):
    from score import scores
    # Before the two fresh held batches. Plug the mean gradient into AdamW.
    xx=stream(i,AGE,26).standard_normal((2,8192,10),dtype=np.float32).astype(float)
    one=meanstep(initial,xx[0],AGE+1)
    two=meanstep(one,xx[1],AGE+2)
    reset=meanstep(treatments(one)[1],xx[1],AGE+2)
    start=initial[:,0]
    pred=np.stack([start,one[:,0],two[:,0],reset[:,0]])
    x=stream(i,AGE,27).standard_normal((2048,9))
    z=scores(pred.reshape(-1,432),x)[0][:,:3]
    return dict(proj=project(pred,start),effect=z[::2]-z[1::2])

def steps(i,s,b,t):
    import torch
    from trial import follow
    x=torch.tensor(b[None])
    y=x.argsort(dim=2,stable=True)[:,:,-2]
    results=[follow(i,state,t,x,y,(1,)) for state in s]
    return np.stack([r[1] for r in results]),np.stack([r[2] for r in results])

def measure(i,initial):
    from score import scores
    seq=stream(i,AGE,24).standard_normal((2,1024,10),dtype=np.float32).astype(float)
    first,g1=steps(i,initial,seq[0],AGE+1)
    states=treatments(first)
    second,g2=steps(i,states.reshape(-1,3,432),seq[1],AGE+2)
    second=second.reshape(N,2,3,432)
    g2=g2.reshape(N,2,432)
    np.testing.assert_array_equal(g2,np.tile(g2[0],(N,1,1)))
    # Compute the predicted second-moment denominator on the actual ordinary step.
    lr=rate(AGE+2)
    denom=np.sqrt(second[0,:,2]/(1-.999**(AGE+3)))+1.e-8
    exact=lr*.9*(first[:,1]-first[:,1].mean(0))/((1-.9**(AGE+3))*denom)
    actual=second[1,:,0]-second[0,:,0]
    err=abs(exact-actual).max()
    assert err<1.e-12,err
    delta=first[:,0]-(1-.001*rate(AGE+1))*initial[:,0]
    approx=-.9*(delta-delta.mean(0))
    norms=np.linalg.norm(actual)
    relerr=np.linalg.norm(actual-approx)/norms
    # Compare at the same old and new weights, same actual second gradient.
    full=np.concatenate([initial[None,:,0],first[None,:,0],second[:,:,0],
                         (second[0,:,0]+approx)[None]],axis=0)
    xp=stream(i,AGE,25).standard_normal((4096,9))
    z=scores(full.reshape(-1,432),xp)[0][:,:3]
    return dict(proj=project(full,initial[:,0]),effect=z[::2]-z[1::2],
                err=np.array([err,relerr]),shift=actual,
                correction=approx,firstg=g1,firstw=first[:,0],secondw=second[[0,1],:,0])

def run(kind,n):
    d=load(HOME/'live_main.npz')
    if kind=='live': assert (HOME/'carry_prior.npz').exists()
    tic=process_time()
    data=[]
    for i in range(n):
        s=np.stack([d['after'][i]]*2)
        s[:,0]=d['allarms'][i,0]
        row=(estimate if kind=='prior' else measure)(i,s)
        data.append(row)
        if i==0 or (i+1)%32==0: print(kind,i+1,'CPU',round(process_time()-tic,3))
    out={k:np.stack([row[k] for row in data]) for k in data[0]}
    path=HOME/f'carry_{kind}.npz'
    if n==len(d['ids']):
        store(path,ids=d['ids'],**out)
    elif path.exists():
        old=load(path)
        for k,val in out.items(): np.testing.assert_array_equal(val,old[k][:n])
        print('exact subset',kind,n)
    print('mean G, projection',out['effect'][:,:,0].mean(0),out['proj'].mean(0))

def report():
    p,d=[load(HOME/f'carry_{label}.npz') for label in ('prior','live')]
    np.testing.assert_array_equal(p['ids'],d['ids'])
    n=len(p['ids'])
    s=Stats(n,5499070)
    print('\nExploratory moment carry, new suffix j24 and prefixes j25. 8192-row gradient forecast j26, 2048 prefixes j27.')
    print('Columns G, A, B, projection on the original weight difference')
    for label,y,z in zip(('old','+1','+2','+2 m equal'),p['effect'].transpose(1,0,2),p['proj'].T):
        print('pred',label,y.mean(0),z.mean())
    for label,y,z in zip(('old','+1',*ARMS,'m proxy'),d['effect'].transpose(1,0,2),d['proj'].T):
        print('actual',label,*[s.mean(a) for a in y.T],s.mean(z))
    for k,label in enumerate(ARMS[1:],3):
        print(label,'minus ordinary G A projection',*[s.mean(a) for a in (d['effect'][:,k,:2]-d['effect'][:,2,:2]).T],
              s.mean(d['proj'][:,k]-d['proj'][:,2]))
    print('Share of total mean m rescue from R alone',s.ratio(d['effect'][:,6,0]-d['effect'][:,2,0],
           d['effect'][:,3,0]-d['effect'][:,2,0]))
    print('G difference m+v vs m',s.mean(d['effect'][:,5,0]-d['effect'][:,3,0]))
    print('G nonadditivity of mR,maO',s.mean(d['effect'][:,3,0]+d['effect'][:,2,0]-d['effect'][:,6,0]-d['effect'][:,7,0]))
    print('exact m correction max',d['err'][:,0].max(),'-.9 proxy fractional norm error mean/median/max',
          s.mean(d['err'][:,1]),np.median(d['err'][:,1]),d['err'][:,1].max())
    print('proxy G abs error and ratio over zero correction',
          s.mean(abs(d['effect'][:,3,0]-d['effect'][:,-1,0])),
          s.ratio(abs(d['effect'][:,3,0]-d['effect'][:,-1,0]),abs(d['effect'][:,3,0]-d['effect'][:,2,0])))
    m=n//2
    sub=Stats(m,5499071)
    print('Held last half MSE / zero. Regression fit only on first half of the exploratory new suffix.')
    base=load(HOME/'live_main.npz')
    init=base['allscore'][:,0,:3]-base['allscore'][:,1,:3]
    X=np.c_[np.ones(n),init,base['validation'][:,0]-base['validation'][:,1]]
    for key,arr,rows in [('projection','proj',None),('G','effect',0),('A','effect',1)]:
        truth=d[arr] if rows is None else d[arr][:,:,rows]
        pred=p[arr] if rows is None else p[arr][:,:,rows]
        for k,label in enumerate(('+1','+2','+2 m'),1):
            target=truth[:,k]
            ref=target[m:]
            ols=X@np.linalg.lstsq(X[:m],target[:m],rcond=None)[0]
            M=np.c_[np.ones(n),pred[:,k]]
            cal=M@np.linalg.lstsq(M[:m],target[:m],rcond=None)[0]
            print(key,label,'plug, calibrated plug, plain regression, copy, mean, sign',
                  *[sub.ratio((a[m:]-ref)**2,ref**2) for a in (pred[:,k],cal,ols,truth[:,0],np.full(n,target[:m].mean()))],
                  sub.mean(ref*pred[m:,k]>0))
            if key=='G':
                scalar=p['proj'][m:,k]*init[m:,0]
                num=(pred[m:,k]-ref)**2
                print('  rollout MSE / OLS and scalar projection MSE / zero',
                      sub.ratio(num,(ols[m:]-ref)**2),sub.ratio((scalar-ref)**2,ref**2))

if __name__=='__main__':
    if sys.argv[1]=='report': report()
    else: run(sys.argv[1],int(sys.argv[2]))
