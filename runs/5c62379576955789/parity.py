"""Adversarial witnesses. Discovery by optimization, separate integer verification."""
import sys
from time import process_time

import numpy as np
import torch

from az.field import unpack
from az.model import integer_logits
from triples import SAVE, answer, digest, weights, FIT
from cubes import BITS, PAIRS, PARITY, choose, sample, hole, ninth
from choice import path, raw, scores

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def search(w,seed,n,steps,t):
    g = np.random.default_rng(seed)
    a,r,o = (torch.tensor(v,dtype=torch.float32) for v in w)
    x = torch.tensor(g.standard_normal((n,10)),dtype=torch.float32)
    mask = np.zeros((n,8,10),np.float32)
    ij = PAIRS[g.integers(28,size=n)]
    sites = np.column_stack((ij,np.full(n,t)))
    mask[np.arange(n)[:,None],:,sites] = (2*BITS.T-1)[None]
    mod = torch.tensor(mask)

    def logits(data):
        u = data.reshape(-1,10)
        h = torch.relu(u[:,:1]*a)
        for j in range(1,10):
            h = torch.relu(h@r.T+u[:,j:j+1]*a)
        return h@o.T

    z = logits(x)
    scale = (z-z.mean(1,keepdim=True)).square().mean().sqrt().item()
    labels = z.topk(2,dim=1).indices
    alt = ((PARITY<0).astype(int)+g.integers(2,size=(n,1)))%2
    y = torch.gather(labels,1,torch.tensor(alt))[:,:,None]
    hots = torch.zeros((n,8,10)).scatter_(2,y,1.)
    top = x.argmax(1,keepdim=True)
    aim = x.scatter(1,labels,-1e4).scatter(1,top,-1e4).argmax(1,keepdim=True)
    exclude = torch.zeros_like(x).scatter(1,top,1).scatter(1,aim,1)
    force = (torch.arange(n)%2).float()
    mix = torch.tensor([.0,.0,5.,5.,1.,1.])[torch.arange(n)%6]
    rival = torch.gather(labels,1,torch.tensor(1-alt))[:,:,None]
    u = x.clone().requires_grad_(True)
    v = torch.tensor(g.uniform(.2,1.,x.shape),dtype=u.dtype,requires_grad=True)
    opt = torch.optim.Adam((u,v),lr=.035)
    best = torch.full((n,),-1e20)
    grid = torch.zeros_like(mod)
    for k in range(steps):
        opt.zero_grad(set_to_none=True)
        a0 = u[:,None,:]+v[:,None,:]*mod
        raw = logits(a0).reshape(n,8,10)/scale
        logits0 = (raw-raw.gather(2,y)-hots*1e3)
        with torch.no_grad():
            margin = -logits0.amax((1,2))
            better = margin>best
            best[better]=margin[better]
            grid[better]=a0[better]
        beta = 1.8*175**(k/steps)
        loss = torch.logsumexp(beta*logits0.flatten(1),1)/beta
        loss = loss+mix*torch.clamp(logits0.gather(2,rival)[:,:,0].mean(1),min=-.1)*max(0,1-1.8*k/steps)
        m = a0.gather(2,aim[:,None,:].expand(-1,8,-1))[:,:,0]
        hi = a0.gather(2,top[:,None,:].expand(-1,8,-1))[:,:,0]
        low = (a0-1e3*exclude[:,None,:]).amax(2)
        penalty = (torch.relu(low-m+.04)+torch.relu(m-hi+.04)).mean(1)
        tail = (loss+.0001*((u-x)**2+v**2).sum(1)+force*.65*penalty).sum()
        tail.backward()
        opt.param_groups[0]['lr'] = .035*.04**((k/steps)**2)
        opt.step()
    count = int((best>1e-5).sum())
    ok = torch.nonzero(best>1e-5).flatten()
    if len(ok)==0:
        return count,best.max().item(),None
    ideals = torch.tensor(answer(grid[ok].reshape(-1,10).numpy())).reshape(-1,8)
    wrong = (ideals!=y[ok,:,0]).sum(1)
    winner = ok[(wrong+best[ok].clamp(max=.95)).argmax()]
    return count,best.max().item(),(grid[winner].numpy(),ij[winner])


def certify(w,g,ij,t):
    for scale in (16,64,256,1024,16384,1048576):
        x = np.rint(g*scale).astype(np.int64)
        if (np.diff(np.sort(x)[:,-3:],axis=1)<=0).any():
            continue
        z,den = integer_logits(w,x)
        u = np.sort(z,axis=1)
        gap = np.min(u[:,-1]-u[:,-2])/den
        c = z.argmax(1)
        if gap<=0 or c[0]==c[1] or not np.array_equal(c,c[(PARITY>0).astype(int)]):
            continue
        where = np.r_[ij,t]
        test = np.broadcast_to(x[0],(8,10)).copy()
        test[:,where] = np.where(BITS,x[7,where],x[0,where])
        np.testing.assert_array_equal(x,test)
        assert len(np.unique(x,axis=0))==8
        return x,c,gap,scale
    return None


def exact(w,x,sites,t):
    """Integer judgments and margins under the same seven-corner predictions."""
    base = max(float(v).as_integer_ratio()[1] for p in w for v in p.flat)
    a,r,o = [(p*base).astype(np.int64).astype(object) for p in w]
    h = np.zeros((8,16),dtype=object)
    for j,v in enumerate(x[:,:9].astype(object).T):
        h = np.maximum(h@r.T + v[:,None]*base**j*a,0)
    v10 = x[:,9,None].astype(object)*base**9*a
    last = np.maximum(h@r.T+v10,0)
    z = last@o.T
    np.testing.assert_array_equal(z,integer_logits(w,x)[0])
    def lower(u):
        b = PARITY.astype(np.int64)
        return u-b[:,None]*(b@u)
    p = lower(last)
    if t==9:
        corrected = p.copy()
        corrected[:,sites] = last[:,sites]
    else:
        corrected = np.maximum(lower(h)@r.T+v10,0)
    return (p@o.T).argmax(1), (corrected@o.T).argmax(1)


def evaluate(i,age,t,w,cub,dev,cal):
    check = certify(w,*cub,t)
    if check is None:
        print('rounding failed',i,age,t+1)
        return
    x,c,gap,b = check
    ij = cub[1]
    sites = choose(w,cal,t)
    a = answer(x)
    q,e = exact(w,x,sites['exc'],t)
    alt = x[::-1, np.r_[ij,t]]/b
    cases = (w,x/b,np.tile(ij,(8,1)),alt)
    base,corr = hole(*cases,sites['exc']) if t==9 else ninth(*cases)[:2]
    if not np.array_equal(e,(base+corr).argmax(1)):
        print('numeric tie or disagreement, integer authoritative',i,age,t+1)
    assert (q!=c).any()
    print('witness',i,age,t+1,'sites',*ij,'base',*x[0],'other',*x[7,np.r_[ij,t]],'den',b,
          'gap',gap,'choices',*c,'task',*a,'pair',*q,'gates',*e)
    methods = {'sort':a,'pair':q,'gates':e}
    if t==9:
        methods['strength']=exact(w,x,sites['strength'],t)[1]
    if not dev:
        with np.load(path(i,age,'')) as coeff:
            z=scores(x/b,'Wide',0,coeff['P'])
            methods['P']=z.argmax(1)
            for k in ('T','C','W'):
                methods[k]=(z+raw(x/b,k)@coeff[k]).argmax(1)
            assert (methods['P']!=c).any() and (methods['W']!=c).any()
        if age==4096:
            for tag in ('D9','D10','L9','V9','L10'):
                z,_ = integer_logits(weights(i,tag+str(age)),x)
                methods[tag]=z.argmax(1)
    print('hard',i,age,t+1,*(f'{k}=' + ''.join(str(u) for u in y) for k,y in methods.items()))
    return dict(constant=int(np.unique(a).size==1),allWrong=int((a!=c).all()),
                both=int((a!=c).all() and np.unique(a).size==1),
                **{k:int((y==c).sum()) for k,y in methods.items()})


def run(dev):
    cal = sample(1937530 if dev else 1925001,8192)
    n,steps = 1024,176
    table={}
    for i in range(1 if dev else FIT):
        for age in (1024,4096):
            if dev:
                with np.load(SAVE/f'd{i}.npz') as src:
                    w = unpack(src[f'N{age}'][0],16,10)
            else:
                w = weights(i,f'N{age}')
            for t in (8,9):
                start = process_time()
                seed = (1937590 if dev else 1930000)+i
                count,best,cub = search(w,seed,n,steps,t)
                print('search',seed,i,age,t+1,digest(*w),n,steps,count,best,process_time()-start)
                rows = table.setdefault((age,t+1),[])
                if cub:
                    values = evaluate(i,age,t,w,cub,dev,cal)
                    if values is not None:
                        rows.append(values)
    for (age,t),rows in table.items():
        print('certified',age,t,len(rows),'of',1 if dev else FIT)
        if rows:
            for key in rows[0]:
                z = np.array([q[key] for q in rows])
                print('on certified',age,t,key,'sum',z.sum(),'perfect',np.sum(z==8))


if __name__=='__main__':
    run('dev' in sys.argv)
