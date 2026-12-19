"""Independent gradient, optimizer, split and exact-support checks."""
import sys
import time
from scipy.integrate import quad
from scipy.special import expit

from study import *
from experiments.tiny_sectors import sectors as rational

DEV = [980018,980026,980041,980127,980173,980190,980197,980216,
       980285,980298,980360,980379,980412,980433,980446,980671]


def quality(w):
    # Record support from exact sector signs before converting angular masses to float.
    signs=set()
    tie=acc=0.
    for mass,sign,label in rational(tiny.unpack(w)):
        signs.add(sign)
        tie += mass*(sign==0)
        acc += mass*((sign>0)==label)
    s = 2 if not signs- {0} else int(-1 in signs)-int(1 in signs)
    assert s==sectors(w), (w,s,sectors(w))
    return s,tie,acc


def gradients(ws, data, detach=False):
    """Direct per-row CE, silent if and only if h0 vanishes, no scalar simplification."""
    n,arms,_ = ws.shape
    w=torch.tensor(ws,requires_grad=True)
    a=w[:,:,None,:2]
    x,y=torch.tensor(data).unbind(1)
    h=torch.relu(a*x[:,None,:,None])
    if detach:
        h = torch.cat([h[:,:1],h[:,1:].detach()],dim=1)
    silent=(h==0).all(-1)
    z=torch.relu(h @ w[:,:,2:6].reshape(n,arms,2,2).transpose(-2,-1)+a*y[:,None,:,None])
    logits=z @ w[:,:,6:10].reshape(n,arms,2,2).transpose(-2,-1)
    target=(y<x).long()[:,None,:].expand(-1,arms,-1)
    cost=torch.nn.functional.cross_entropy(logits.reshape(-1,2),target.reshape(-1),reduction="none")
    gq,=torch.autograd.grad((cost*silent.flatten()).sum()/BATCH,w,retain_graph=True)
    g,=torch.autograd.grad(cost.sum()/BATCH,w)
    return g.numpy(), gq.numpy()


def grad_stream(path, rng, detach=False):
    for i in range(0,len(path),8):
        w=path[i:i+8]
        gg,qq = gradients(w,rng.standard_normal((len(w),2,BATCH)),detach)
        yield from zip(gg,qq)


def lr(t):
    return .04/np.sqrt(2)*min(t/16384,1)*max(.01,.01**(2*t/2**20))


def prefix_check(row):
    path=tiny.train(np.tile(row["start"],(2,1)),int(row["seed"])+3100000,CUT,RELEASE)
    np.testing.assert_array_equal(path[-1],row["duo"][:,0])
    rng=np.random.default_rng(int(row["seed"])+3100000)
    m=v=q=0
    errors=np.zeros(5)
    for t,(g,gq) in enumerate(grad_stream(path[:-1],rng,True)):
        if t==CUT-64:
            tail = 0
        if t>=CUT-64:
            tail = .999*tail+.001*g**2
        q=.9*q+.1*gq
        m=.9*m+.1*g
        v=.999*v+.001*g**2
        pred=path[t]*(1-.001*lr(t))-lr(t)*m/(1-.9**(t+1))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
        errors[0]=max(errors[0],abs(pred-path[t+1]).max())
    errors[1:]=[abs(x-y).max() for x,y in ((m,row["duo"][:,1]),(v,row["duo"][:,2]),
                (q[row["arm"],8:],row["q"]),(tail,row["tail"]))]
    assert max(errors)<2e-12,errors
    return errors


def expected(row, path, names):
    """Independent v tracks including native, no gap reconstruction. Each pre-step w is fixed."""
    arm,k=int(row["arm"]),int(row["k"])
    a=row["duo"][arm]
    j=1-k
    col = {"j":[6+j,8+j],"k":[6+k,8+k],"J":[2+3*j],"K":[2+3*k],"a":[j],"b":[k]}
    n=len(names)
    def expand(v):
        return np.tile(v,(n,1))
    m=expand(a[1])
    v=expand(a[2])
    donor=row["duo"][1-arm]
    vfull=v.copy()
    q=expand(np.r_[np.zeros(6),-row["q"],row["q"]])
    eps=np.full_like(v,1e-8)
    for i,name in enumerate(names):
        if name in "M C O R B Fresh Odir Olen Oj Ok".split():
            m[i]=0
            if name!="M":
                v[i,:2]=vfull[i,:2]=0
            if name in ["O","B","Fresh","Odir","Olen"]:
                v[i,6:]=0
            if name in ["R","B","Fresh"]:
                v[i,2:6]=0
            if name in ["Oj","Ok"]:
                v[i,col[name[-1]]]=0
        elif name in ["N","GN"]:
            pass
        elif name in ["Mj","Mk","Pmj"]:
            ix=col[name[-1]]
            m[i,ix]=donor[1,ix] if name=="Pmj" else 0.
        elif name in ["Pj","Pk","Pdj"]:
            ix=col[name[-1]]
            v[i,ix]=donor[2,ix]
        elif name in ["Sj","Sk"]:
            v[i,col[name[1]]] /= 64
        else:
            ix=col[name[0] if name[0] in ("j","k") else name[-1]]
            v[i,ix]=row["tail"][arm,ix]
            if name in ["Ej","Ek"]:
                eps[i,ix]=1e-12
    clock=np.full((n,1),CUT)
    clock[[u=="Fresh" for u in names]]=0
    prev=np.concatenate([expand(a[0])[None],path[:-1]])
    errors=np.zeros(n)
    identity=0.
    for t,(g,gq) in enumerate(grad_stream(prev,suffix_rng(row))):
        w=prev[t]
        m=.9*m+.1*g
        q=.9*q+.1*gq
        v=.999*v+.001*g*g
        vfull=.999*vfull+.001*g*g
        eta=lr(t+CUT)
        b=clock+t+1
        s=(1-.9**b)*(np.sqrt(v/(1-.999**b))+eps)
        normal=(1-.9**b)*(np.sqrt(vfull/(1-.999**b))+1e-8)
        edit=-eta*(.001*w+m/s)
        original=-eta*(.001*w+m/normal)
        loss=edit.copy()
        def norm(x):
            return np.linalg.norm(x)
        for i,name in enumerate(names):
            if name in ("Odir","Dj","Dk","Pdj"):
                loss[i]*=norm(original[i])/norm(edit[i])
            if name in ("Olen","Lj","Lk"):
                loss[i]=original[i]*norm(edit[i])/norm(original[i])
            if name in ("GN","Gj","Gk"):
                loss[i]*=eta/norm(edit[i])
            if name in ("Qj","Qk","Xj","Xk"):
                f=q[i] if name[0]=="Q" else m[i]-q[i]
                loss[i]=-eta*(.001*w[i]+f/s[i]+(m[i]-f)/normal[i])
            if name in ("j64","k64","j512","k512") and t+1==int(name[1:]):
                v[i]=vfull[i]
        errors=np.maximum(errors,abs((w+loss)-path[t]).max(1))
        if t==0:
            for unit in ("j","k"):
                qx=[names.index(v+unit) for v in "QXT"]
                identity=max(identity,abs(path[t,qx[0]]+path[t,qx[1]]-path[t,qx[2]]-path[t,0]).max())
    return errors,identity,q[:,8:]


def check(row, steps):
    errors=prefix_check(row)
    path,_,q,stats=run(row,stop=CUT+steps,audit=True)
    update,identity,refq=expected(row,path,ARMS)
    ix=[ARMS.index(v) for v in ["Qj","Qk","Xj","Xk"]]
    qerr=abs(q[ix]-refq[ix]).max()
    print("seed steps",row["seed"],steps,"prefix W m v q tail",errors,
          "max all-step discrepancy",update.max(),ARMS[update.argmax()],"split identity",
          identity,"Q track",qerr,"length",stats[:,4].max(),flush=True)
    assert max(update.max(),identity,qerr,stats[:,4].max())<2e-10
    for u in ("j","k"):
        for h in (64,512):
            np.testing.assert_array_equal(path[:h,ARMS.index("T"+u)],path[:h,ARMS.index(u+str(h))])
    for i in [0,1,2,6,9]:
        quality(path[-1,i])


def theory():
    for c in (1,2,3,5,10,100):
        h=quad(lambda y:.5*y*expit(-c*y)*np.exp(-.5*y*y)/np.sqrt(2*np.pi),
               0,np.inf,epsabs=1e-15)[0]
        upper=np.pi**2/(24*np.sqrt(2*np.pi)*c*c)
        assert 1-7*np.pi**2/(20*c*c)<=h/upper<=1
        print("C H H/upper",c,h,h/upper)
    rng=np.random.default_rng(161)
    for w in rng.integers(-2,3,size=(500,10)).astype(float):
        quality(w)


def preflight(n,steps):
    build()
    theory()
    starts=np.stack([tiny.initial(s) for s in DEV[:n]])
    weak,_=design(starts)
    rows=[prefix(s,w,f) for s,w,f in zip(DEV,starts,weak)]
    if steps:
        check(rows[0],steps)
        if n>1:
            check(rows[-1],min(9,steps))
    tic=time.process_time()
    z=stack(list(paired(run,rows)))
    print("pilot",n,"runs",len(ARMS),"cpu",time.process_time()-tic,
          "per row",(time.process_time()-tic)/n,flush=True)
    if (ROOT/"sensitive.npz").exists():
        ref=np.load(ROOT/"sensitive.npz")
        idx=np.searchsorted(ref["seed"],z["seed"])
        np.testing.assert_array_equal(z["final"][:,0,0],ref["final"][idx,stack(rows)["arm"],0])
        print("all dev native warm endpoints exact vs e74303c")
    print("max length discrepancy",z["stats"][:,:,4].max(),
          "global cumulative range",np.ptp(z["stats"][:,31:34,0]))
    assert z["stats"][:,:,4].max()<1e-10 and np.ptp(z["stats"][:,31:34,0])<1e-9
    return rows,z


if __name__=="__main__":
    preflight(*map(int,sys.argv[1:]))
