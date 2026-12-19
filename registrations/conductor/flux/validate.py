"""Independent autograd, masks, covariance and optimizer audit for the exchange experiment."""
import numpy as np
import sys
import torch
from time import process_time
from torch.nn import functional as tf
import acquire as exp

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
def learning(t):
    return .01*min(t/16384,1)*max(.01,.01**(t/524288))
def chain(states,vals):
    n=len(vals)
    p=torch.tensor(np.broadcast_to(states[0],(n,432)).copy(),requires_grad=True)
    x=torch.tensor(vals)
    h=torch.zeros((n,16),dtype=x.dtype)
    for j in range(x.shape[1]):
        h=(torch.bmm(p[:,16:272].reshape(-1,16,16),h[:,:,None]).squeeze(-1)+x[:,j,None]*p[:,:16]).relu()
    y=torch.bmm(p[:,272:].reshape(-1,10,16),h[:,:,None]).squeeze(-1)
    cost=tf.cross_entropy(y,x.argsort(-1)[:,-2],reduction='sum')
    return torch.autograd.grad(cost,p)[0].numpy()
def absolute(u,v):
    return float(np.max(np.abs(u-v)))
def coefs(s,age,u):
    x=np.random.default_rng([883641,u]).standard_normal((8192,10))
    F=np.vstack([chain(s,b) for b in np.split(x,8)])
    P=.1*learning(age)/(np.sqrt(s[2]/(1-.999**age))+1.e-8)
    C=np.cov((P*F).T)/512
    _,c,_,f=exp.kernel(s,age,len(x),[883641,u])
    df=absolute(f,F-F.mean(0))
    dc=absolute(C,c)/np.max(abs(C))
    assert df<1.e-7 and dc<1.e-10
    print('torch individual gradient absolute, covariance relative errors',df,dc)
    return C,c
def selection(s,age,u,pre):
    C,c=coefs(s,age,u)
    w=exp.field.unpack(s[0],16,10)
    d=exp.draw(w,320,[883640,u])
    J,f=d['J'],d['f']
    n=len(f)
    M=(J.T*f)@J
    E=M*C
    E/=E.sum()
    gen=np.random.default_rng([883642,u])
    S=gen.choice([-1.,1.],(5,432));S[0]=1.
    for t in range(5):
        for col in gen.permutation(432):
            # explicit difference between original and sign-flipped vector
            r=E[col].copy()
            r[col]=0.
            S[(S@r)*S[:,col]>1.e-16,col]*=-1.
    opt=(S@E*S).sum(1).argmin()
    assert np.array_equal(S[opt],pre['mask'][1])
    rows=np.ones((16,432))
    for k in range(16):rows[k,16+16*k:32+16*k]=-1
    sel=np.argmin((rows@E*rows).sum(1))
    np.testing.assert_array_equal(pre['mask'][13],rows[sel])
    rng=np.random.default_rng([883646,u])
    for k in range(10):
        ix=np.where(d['k']==k)[0]
        if len(ix):
            idx=rng.choice(ix,min(len(ix),64),replace=False)
            exp.audit(w,d['x'][idx],d['p'][idx],d['q'][idx],k,J[idx],d['g'][idx])
    cs,cv=np.linalg.eigh(C)
    A=cv[:,-64:]*np.sqrt(np.maximum(cs[-64:],0))
    resid=np.maximum(0,np.diag(C)-np.sum(A**2,1))
    ma=0
    for sign,mass in zip(pre['mask'],pre['exact']):
        V=J*sign
        rate=f*np.sqrt(2/np.pi)*np.sqrt(((V@A)**2).sum(1)+(J**2)@resid)
        np.testing.assert_allclose(rate.sum(),mass.sum(),rtol=1e-9)
        ma=max(ma,abs(rate.sum()-mass.sum()))
    print('independent coordinate and row match, Torch gradients and two-sided choices at sampled roots checked, maximum mass difference',ma)
def instance(s,age):
    rnn=torch.nn.RNN(1,16,bias=False,batch_first=True,nonlinearity='relu').double()
    out=torch.nn.Linear(16,10,bias=False).double()
    params=[*rnn.parameters(),*out.parameters()]
    opt=torch.optim.AdamW(params,lr=learning(age),weight_decay=.001)
    for p,val in zip(params,np.split(s,[16,272],axis=1)):
        w,m,v=torch.tensor(val).reshape(3,*p.shape)
        p.data.copy_(w)
        opt.state[p]=dict(step=torch.tensor(float(age)),exp_avg=m.clone(),exp_avg_sq=v.clone())
    def forward(x):
        return out(rnn(x.unsqueeze(-1))[1][0])
    def step(t,x=None,g=None):
        opt.param_groups[0]['lr']=learning(t)
        opt.zero_grad()
        if g is None:
            x=torch.tensor(x)
            tf.cross_entropy(forward(x),x.argsort(-1)[:,-2]).backward()
        else:
            for p,r in zip(params,torch.tensor(g).split([16,256,160])):p.grad=r.reshape_as(p)
        opt.step()
        return np.stack([np.concatenate([v.detach().numpy().ravel() for v in vs]) for vs in
                    (params,[opt.state[p]['exp_avg'] for p in params],[opt.state[p]['exp_avg_sq'] for p in params])])
    return forward,step
def full(s,age,u,pre,post,which=0):
    S=pre['mask']
    test=np.random.default_rng([883651,u]).normal(size=(8192,10))
    truth=test.argsort(1)[:,-2]
    draw=np.random.default_rng([883650,u])
    batches=draw.normal(size=(which+1,2,1024,10))[-1]
    g0,g1=[chain(s,x).mean(0) for x in batches]
    moves=np.stack([np.where(S>0,g0,g1),np.where(S>0,g1,g0)])
    native=np.array([instance(s,age)[1](age,g=g) for g in (g0,g1)])
    origin=exp.advance(s,age,np.random.default_rng([883650,u]),S,True)
    if which==0:np.testing.assert_allclose(origin[:,0],native,atol=5.e-14)
    sens=[]
    labels=[]
    t0=process_time()
    for sign,g in zip([1,-1],moves):
        row=[]
        for k in range(len(S)):
            forward,step=instance(s,age)
            now=step(age,g=g[k])
            expected=np.where(sign*S[k]>0,*native)
            np.testing.assert_array_equal(now,expected)
            def predict():
                with torch.no_grad():return forward(torch.tensor(test)).argmax(1).numpy()
            cells=[predict()]
            if k in exp.follow:
                feed=np.random.default_rng([883653,u,which])
                for h in range(1,64):
                    st=step(age+h,x=feed.normal(size=(1024,10)))
                    if h in (3,15,63):cells.append(predict())
            row.append(cells)
        labels.append(row)
    def histogram(l,r):
        v=np.zeros((10,10,10),dtype=np.int64)
        dif=l!=r
        np.add.at(v,(l[dif],r[dif],truth[dif]),1)
        return v
    grid,a=labels
    count=0
    for k in range(len(S)):
        np.testing.assert_array_equal(histogram(grid[k][0],a[k][0]),post['grid'][which,k])
        count+=1
        if k in exp.follow:
            j=list(exp.follow).index(k)
            for r in range(1,4):
                np.testing.assert_array_equal(histogram(grid[k][r],a[k][r]),post['future'][which,r-1,j])
                count+=1
    print('stock Torch AdamW exact exchange, all',count,'paired histograms match, CPU',process_time()-t0)
def validate(i,j,dev):
    age=exp.ages[j];u=(700+i*4+j) if dev else exp.key(i,j)
    s=exp.init(i,j,dev)
    pre=exp.proposals(i,j,dev)
    if not dev:assert exp.digest(dict(np.load(exp.fname('pre',i,j))))==exp.digest(pre)
    selection(s,age,u,pre)
    post=exp.observe(s,age,u,pre['mask'],n=2,dev=True) if dev else dict(np.load(exp.fname('post',i,j)))
    full(s,age,u,pre,post)
if __name__=='__main__':
    validate(int(sys.argv[2]),int(sys.argv[3]),sys.argv[1]=='dev')
