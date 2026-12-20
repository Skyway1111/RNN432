"""Independent autograd of design and inequality reconstruction of matched effects."""
import torch as t
from study import *
from verify import direct,choose
from steer import filename
from live import train

def torchscore(w,rows,d):
    a,r,o=[t.tensor(s) for s in unpack(w,d)]
    r.requires_grad_(True)
    x=t.tensor(rows)
    h=t.zeros((len(x),d),dtype=t.double)
    for tok in x.T: h=t.relu(t.nn.functional.linear(h,r)+tok[:,None]*a)
    y=t.nn.functional.linear(h,o)
    tau=.25
    phi=t.distributions.Normal(t.tensor(0.,dtype=t.double),t.tensor(1.,dtype=t.double))
    m,indices=t.topk(x[:,:-1],2,dim=1)
    delta=((x[:,-1]>m[:,0]).double()-(x[:,-1]<m[:,1]).double()
           -phi.cdf(-m[:,0])+phi.cdf(m[:,1]))/2
    q=(y/tau).softmax(1)
    a1=q.gather(1,indices)
    a2=(y.gather(1,indices)/tau).softmax(1)
    target=t.topk(x,2,dim=1).indices[:,1]
    values=((delta*(a1[:,0]-a1[:,1])).sum(),q[t.arange(len(x)),target].sum(),
            (delta*(a2[:,0]-a2[:,1])).sum())
    return np.stack([t.autograd.grad(z,r,retain_graph=True)[0].numpy().ravel() for z in values])

def rebuild(g,i,w,a,live,adjusted,repeat):
    # QR projection from native direction and gradient.
    d,n=sz(g)
    rr=slice(d,d+d*d)
    stream=5 if repeat else 3
    delta,gradient,checks=train(g,i,stream)
    np.testing.assert_array_equal(delta[0],live['delta'][i])
    v=delta[0,rr]
    f=gradient[rr]
    P=np.eye(len(v))-np.outer(f,f)/(f@f)
    center=delta[0].copy()
    center[rr]-=.04*P@v
    r=.28*np.linalg.norm(P@v)
    q=np.linalg.qr(np.stack([v,f],1))[0]
    project=np.eye(len(v))-q@q.T
    u=unit(a['scores'][i]@project)
    directions=unit(u[0]-u[1:])
    bx=inputs(g,i,stream,1)[0].astype(float)
    if adjusted:
        b=grad(w+center,d,bx)[rr]@project
        y=unit(b-(directions@b)[:,None]*directions)
        th=live['angles'][i,3:5,None]
        directions=directions*np.cos(th)+y*np.sin(th)
    steps=np.tile(center,(2,2,1))
    steps[:,0,rr]+=r*directions
    steps[:,1,rr]-=r*directions
    x=rng(5208800+i if repeat else key(g,i,4)).standard_normal((4096,n-1))
    base=choose(*direct(w,x,d),x)
    err=np.zeros(4)
    for j in range(2):
        for k in (0,1):
            h=w+steps[j,k]
            model=direct(h,x,d)
            ga=choose(*model,x)-base
            binary=choose(*model,x,True)[0]
            aa,bb,oo=[t.tensor(z) for z in unpack(h,d)]
            tx=t.tensor(bx)
            state=t.zeros((len(tx),d),dtype=t.double)
            for token in tx.T: state=t.relu(t.nn.functional.linear(state,bb)+token[:,None]*aa)
            labels=t.sort(tx,dim=1,stable=True).indices[:,-2]
            ce=t.nn.functional.cross_entropy(t.nn.functional.linear(state,oo),labels).item()
            err=np.maximum(err,abs(np.r_[ga,binary,ce]-live['post'][i,j+3,k]))
    return err

def check(count,balanced=True):
    g=6; d,n=sz(g)
    a=dict(np.load(filename(g,'lock')))
    kinds=['test','repeat']+(['balance','balance-repeat'] if balanced else [])
    z=[dict(np.load(filename(g,k))) for k in kinds]
    full=[]
    for i in np.linspace(0,127,count,dtype=int):
        w=raw(g)[0][i,0].astype(float)
        x=rng(key(g,i,1)).standard_normal((32768,n))
        ds=np.sum([torchscore(w+a['estimate'][i],u,d) for u in np.array_split(x,16)],axis=0)/len(x)
        full.append(np.r_[np.max(abs(ds-a['scores'][i])),
                     np.concatenate([rebuild(g,i,w,a,y,'balance' in k,'repeat' in k) for y,k in zip(z,kinds)])])
    worst=np.max(full,axis=0)
    print('independent autograd max abs, starts',count,worst[0])
    for k,row in zip(kinds,worst[1:].reshape(-1,4)):
        print('independent matched reconstruction G A B CE',k,row)
    assert worst.max()<1.e-9

if __name__=='__main__':
    import sys
    check(int(sys.argv[1]),'pilot' not in sys.argv)
