"""Compare copying slow coordinates with choosing a local or future projection."""
from pilot import *
from scipy.special import expit,logit
def coords(W):
    theta=c.pack(W,FORK)[0]
    A,B,l,g=c.coord(theta)
    return np.column_stack((np.log(theta[:,:2]),np.log(A/B)))
def setcoord(N,x):
    # Fix both cutoffs, margin slope and overlap heights. Keep Adam and readout-common fixed.
    z=N.copy()
    u=c.pack(z,FORK)[0]
    A,B,l,g=c.coord(u)
    u[:,:2]=np.exp(x[:,:2])
    f=expit(x[:,2])
    v=c.rebuild(u,(A+B)*f,(A+B)*(1-f),l,g)
    z[:,0]=c.expand(N[:,0],v)
    return z
def via(N,u):
    if u.ndim==2:return setcoord(N,u)
    return setcoord(np.repeat(N,u.shape[1],0),u.reshape(-1,3)).reshape(len(u),-1,3,10)
def policyvec(src,age,block=2048):
    out=[]
    for start in range(0,len(src),256):
        row=src[start:start+256]
        opts=np.repeat(np.array([policy()],float),len(row),axis=0)
        f=c.forecast(row,age,opts,[TOTAL-age],'full',block)
        if not np.all(f.valid):print('invalid',np.sum(~f.valid),flush=True)
        out.append(f.weights(row[:,0])[:,0])
    return np.concatenate(out)
def project(N,R,age,horizon=False,iterations=3,block=2048,scale=False):
    x=coords(R)
    if scale:x[:,2]=coords(N)[:,2]
    d=2 if scale else 3
    e=np.zeros((1+d,3));e[1:,:d]=np.eye(d)*.00001
    def endpoint(s):
        return policyvec(s,age,block) if horizon else s[:,0]
    y=endpoint(R)
    for i in range(iterations):
        states=via(N,x[:,None]+e)
        v=endpoint(states.reshape(-1,3,10)).reshape(len(x),1+d,10)
        A=(v[:,1:]-v[:,:1])/.00001
        b=y-v[:,0]
        step=np.linalg.solve(A@A.transpose(0,2,1)+np.eye(d)*1.e-7,A@b[...,None])[...,0]
        x[:,:d]+=np.clip(step,-.3,.3)
    return via(N,x)
def make(N,R,age,block):
    tic=process_time()
    base=construct(N,R)
    rows=[*base[:,:7].transpose(1,0,2,3),base[:,7]]
    for h in [False,True]:
        for threshold in [True,False]:
            z=project(N,R,age,h,2 if h else 5,block,threshold)
            print(h,threshold,'cpu',round(process_time()-tic,1),flush=True)
            rows.append(z)
    return np.stack(rows,1)
names='NRHFUVZBLKXT'
def example(n,age,block):
    a,b=load(OUT)
    ix=list(TAPS).index(age)
    s=b['state'][:n,ix]
    source=make(s[:,0],s[:,1],age,block)
    print('initial',flush=True)
    table(source[:,:,0],names)
    out=generate(source,age,block=1024)
    print('final',flush=True)
    table(out[:,-1],names)
    np.savez_compressed(HERE/f'design{n}_{age}.npz',source=source,out=out,names=names)
if __name__=='__main__':example(*map(int,sys.argv[1:]))
