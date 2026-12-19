"""Exploratory opposed objectives on other ordinary starts. No future labels in the design."""
import sys,time
from scipy.special import softmax,logsumexp,expit
from study import *
from report import boot,band,fmt,ratio,sign

NAMES=['G','A','B','G-A','G-B','random']
def gradients(w,x,d,T=.25):
    a,r,o=unpack(w,d)
    h=[np.zeros((len(x),d))]
    for t in x.T: h.append(np.maximum(h[-1]@r.T+t[:,None]*a,0))
    logits=h[-1]@o.T/T
    p=softmax(logits,axis=1)
    j=np.arange(len(x))
    aa,bb=np.argsort(x[:,:-1],axis=1)[:,-1:-3:-1].T
    y=np.argsort(x,axis=1)[:,-2]
    s=x[j,bb]; m=x[j,aa]
    coeff=((x[:,-1]>m).astype(float)-(x[:,-1]<s)+ndtr(s)-ndtr(-m))/2
    wgt=np.eye(len(o))
    q=wgt[aa]-wgt[bb]
    f=coeff[:,None]*q
    a=wgt[y]
    b=expit(logits[j,aa]-logits[j,bb])[:,None]
    signals=[p*(z-(p*z).sum(1,keepdims=True)) for z in (f,a)]
    signals.append(2*b*(1-b)*f)
    levels=[(p*z).sum()/len(x) for z in (f,a)]+[np.mean((2*b.ravel()-1)*coeff)]
    grads=[]
    for z in signals:
        u=(z@o)/(T*len(x))
        R=np.zeros_like(r)
        for t in range(x.shape[1],1,-1):
            u*=h[t]>0
            R+=u.T@h[t-1]
            u=u@r
        grads.append(R.ravel())
    return np.stack(grads),np.array(levels)

def forks(step,g0,scores,noise,d):
    rr=slice(d,d+d*d)
    q=unit(g0[rr])
    v=step[rr]
    fixed=q*(v@q)
    residual=v-fixed
    t=unit(residual)
    vec=np.vstack([scores,noise])
    pr=unit(vec-(vec@q)[:,None]*q-(vec@t)[:,None]*t)
    U,V,X,rd=pr
    dirs=unit(np.stack([U,V,X,U-V,U-X,rd]))
    center=fixed+.96*residual
    r=.28*np.linalg.norm(residual)
    moves=np.tile(step,(len(dirs),2,1))
    moves[:,:,rr]=center+r*np.stack([dirs,-dirs],axis=1)
    errors=np.array([np.max(abs(norm(moves[:,:,rr])-norm(v))),np.ptp(norm(moves[:,:,rr]-v)),
                     np.max(abs((moves[:,:,rr]-v)@g0[rr]))])
    assert np.max(errors)<1.e-12
    expected=(2*r*dirs)@scores.T
    return moves.reshape(-1,len(step)),expected,errors,pr@pr.T

def binary(model,p):
    # Integrate the a-b-only score without the eight other logits.
    a=model[0][:p.d]
    o=model[0][p.d:].reshape(p.d,p.n).T
    b=model[1]
    ia,ib,s,m,off=p.labels.T
    contrast=o[ia.astype(int)]-o[ib.astype(int)]
    knots=np.sort(np.divide(-b,a,out=np.full_like(b,10),where=a!=0).clip(-10,10),axis=1)
    e=np.column_stack([np.full(len(b),-10),knots,np.full(len(b),10)])
    l,r=e[:,:-1],e[:,1:]
    active=b[:,None]+a*(.5*(l+r))[:,:,None]>0
    u=np.einsum('nti,ni->nt',active,b*contrast)
    v=np.einsum('nti,ni->nt',active,a*contrast)
    split=np.divide(-u,v,out=np.zeros_like(u),where=v!=0)
    lo=np.where(v>0,np.maximum(l,split),l)
    hi=np.where(v<0,np.minimum(r,split),r)
    high=np.maximum(m[:,None],lo)
    low=np.minimum(s[:,None],hi)
    valid=(lo<hi)&((v!=0)|(u>0)|((u==0)&(ia<ib)[:,None]))
    flux=off[:,None]*(ndtr(hi)-ndtr(lo))+np.maximum(0,ndtr(hi)-ndtr(high))-np.maximum(0,ndtr(low)-ndtr(lo))
    # Integrated all-b response vanishes. Flipping to a changes q by two.
    return np.where(valid,flux,0).sum()/len(b)

def forwardloss(w,x,d):
    a,r,o=unpack(w,d)
    h=np.zeros((len(x),d))
    for t in x.T: h=np.maximum(h@r.T+t[:,None]*a,0)
    logits=h@o.T
    y=x.argsort(kind='stable')[:,-2]
    return (logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]).mean()

def lock(g,i):
    d,n=sz(g)
    w=raw(g)[0][i,0].astype(float)
    steps,g0,_=prior(g,i)
    x=rng(key(g,i,1)).standard_normal((32768,n))
    noise=rng(key(g,i,2)).standard_normal(d*d)
    dz=steps[0]
    scores,levels=gradients(w+dz,x,d)
    moves,pred,resid,corr=forks(dz,g0,scores,noise,d)
    # Check soft derivatives by independent central differences on a small panel.
    if i<2:
        r=slice(d,d+d*d)
        v=unit(noise)
        tmp=np.zeros_like(w)
        tmp[r]=v
        eps=1.e-6
        sub=x[:512]
        y=gradients(w+dz,sub,d)[0]@v
        fd=(gradients(w+dz+tmp*eps,sub,d)[1]-gradients(w+dz-tmp*eps,sub,d)[1])/(2*eps)
        np.testing.assert_allclose(fd,y,rtol=1.e-5,atol=1.e-8)
        print('gradient check abs',np.max(abs(y-fd)))
    return dict(estimate=dz,g0=g0,scores=scores,pred=pred,resid=resid,corr=corr,levels=levels)

def test(g,i,a,repeat,balanced=False):
    from live import train
    w=raw(g)[0][i,0].astype(float)
    d,n=sz(g)
    stream=5 if repeat else 3
    step,gradient,checks=train(g,i,stream)
    batch=inputs(g,i,stream,1)[0].astype(float)
    noise=rng(key(g,i,2)).standard_normal(d*d)
    moves,postpred,resid,corr=forks(step[0],gradient,a['scores'][i],noise,d)
    if balanced:
        from balance import equalize
        moves,resid,angles=equalize(w,batch,d,step[0],gradient,moves,forwardloss)
        rr=slice(d,d+d*d)
        postpred=(moves[::2,rr]-moves[1::2,rr])@a['scores'][i].T
    seed=(5208800+i if g==6 else 5209450+i) if repeat else key(g,i,4)
    x=rng(seed).standard_normal((4096,n-1))
    p=Prefix(w,x,d)
    models=[p.base,p.full(step[0])[0],*[p.full(m)[0] for m in moves]]
    vals=p.sweep(models)[0].mean(1)
    scores=vals[1:].reshape(len(NAMES),2,-1)
    b=np.array([binary(m,p) for m in models[2:]]).reshape(len(NAMES),2)
    ce=np.array([forwardloss(w+m,batch,d) for m in moves]).reshape(len(NAMES),2)
    post=np.concatenate([scores[:,:,:2],b[:,:,None],ce[:,:,None]],axis=-1)
    records=dict(post=post,vals=scores,native=vals[0],delta=step[0],resid=resid,corr=corr,
                checks=checks,postpred=postpred)
    if balanced: records.update(angles=angles)
    return records

def filename(g,kind):
    return (HOME if g==6 else TMP)/f'steer{g}{kind}.npz'

def run(kind,g,m):
    start=time.monotonic()
    records=[]
    if kind!='lock': a=dict(np.load(filename(g,'lock')))
    for i in range(m):
        v=lock(g,i) if kind=='lock' else test(g,i,a,'repeat' in kind,'balance' in kind)
        records.append(v)
        if i==0 or (i+1)%16==0: print('steer',kind,i+1,round(time.monotonic()-start,3))
    save(filename(g,kind),ids=raw(g)[1][:m],**{k:np.stack([q[k] for q in records]) for k in v})

def report(g,kind):
    a=dict(np.load(filename(g,'lock')))
    z=dict(np.load(filename(g,kind)))
    B=boot(len(z['ids']),5209970+int('repeat' in kind))
    dz=z['post'][:, :, 0]-z['post'][:, :, 1]
    print('Exploratory separation',kind,g,'n',len(z['ids']),'ids',z['ids'][[0,-1]])
    print('Matched max residuals',z['resid'].max(0),'projected score gradient cosines')
    print(a['corr'][:,:3,:3].mean(0))
    if 'angles' in z: print('mean alignment after CE match vs original direction',fmt(np.cos(z['angles']).mean(0)))
    for j,name in enumerate(NAMES):
        pred=a['pred'][:,j]
        x=dz[:,j]
        print(name,'prior G A B',fmt(pred.mean(0)))
        for k,lab in enumerate(('G','A','B','CE')):
            print(lab,band(B@x[:,k]),'sign fraction positive',np.mean(x[:,k]>0))
        if j in (3,4):
            k=j-2
            joint=(x[:,0]>0)&(x[:,k]<0)
            print(name,'joint',joint.sum(),band(B@joint))
        print('G signed parts via old pair, last, others',fmt((z['vals'][:,j,0,18:21]-z['vals'][:,j,1,18:21]).mean(0)))
    print('G design larger than B design on full G',band(B@(dz[:,0,0]-dz[:,2,0])))
    print('G design first-order vs matched post-reprojection predicted',fmt(z['postpred'][:,0].mean(0)))
    print('A design reverse comparison on accuracy',band(B@(dz[:,1,1]-dz[:,0,1])))

if __name__=='__main__':
    if sys.argv[1]=='report': report(int(sys.argv[2]),sys.argv[3])
    else: run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
