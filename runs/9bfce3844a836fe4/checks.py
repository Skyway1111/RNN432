"""Full-batch autograd, integer support vs rational sectors, exact coupling checks and replay."""
from collections import Counter
from itertools import permutations, product
import json

from experiments.tiny_sectors import sectors
from study import *


def sign_check(w):
    s = {int(v) for _,v,_ in sectors(tiny.unpack(w)) if v}
    return 2 if not s else int(-1 in s)-int(1 in s)


def gradient(w, inputs, detach=False):
    """Every gradient from actual two-logit CE. inputs shape [pool,2,batch]."""
    params = torch.tensor(np.tile(w,(len(inputs),1,1)),requires_grad=True)
    x,y = torch.from_numpy(inputs.transpose(1,0,2))[:, :,None,:,None]
    a = params[...,:2].unsqueeze(2)
    h = torch.relu(x*(a.detach() if detach else a))
    weights = params[...,2:6].reshape(*params.shape[:2],2,2)
    h = torch.relu(h@weights.transpose(-1,-2)+y*a)
    logits = h@params[...,6:].reshape(*params.shape[:2],2,2).transpose(-1,-2)
    labels = (y<x).long().expand(-1,len(w),-1,1)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1,2),labels.reshape(-1),reduction='sum')/B
    return torch.autograd.grad(loss,params)[0].numpy()


def adam(state, g, g2, t):
    lr = .04/np.sqrt(2)*min(1,t/16384)*max(.01,.01**(2*t/2**20))
    w,m,v=state.transpose(1,0,2)
    m = .9*m+.1*g
    v = .999*v+.001*g2**2
    w = w*(1-lr*.001) - lr*(m/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
    return np.stack([w,m,v],1)


def sources(k,coin,t,values):
    """Order K, weak input, cross-edge. Other entries use the native pool by default."""
    c,b,tie,index,part = map(int,coin)
    perm = list(permutations([1,2,3]))[index]
    g = values[:,NAMES.index('Hi'),2+3*k]
    u,v = abs(g[1]-g[0]),abs(g[3]-g[2])
    if 0<abs(u-v)<1e-13:
        raise ValueError((u,v,'near tie'))
    hi = int(u<v or (u==v and not tie))
    g = values[:,NAMES.index('Lo'),2+3*k]
    u,v = abs(g[1]-g[0]),abs(g[3]-g[2])
    lo = int(u>v or (u==v and tie))
    triplet = dict(N='000',R='100',V='000',S='100',KA='110',KC='101',T='111',KB='100',
                   KO='100',KR='101',All='111',I='123',IA='113',IC='121',IAC='122',
                   Hi=str(hi)+'00',Lo=str(lo)+'00',Coin=str(c)+'00',Block=str(b)+'00',
                   Early=str(int(t<12288))+'00',Late=str(int(t>=12288))+'00',A='010',C='001')
    for tag,code in [('M3',['111','123','123']),('M2',['113','121','122'])]:
        triplet[tag]=[perm[int(a)-1] for a in code[part]]
    s=np.zeros((len(NAMES),10),int)
    for i,name in enumerate(NAMES):
        if name=='All':
            s[i]=1
        elif name=='KO':
            s[i,6:]=1
        elif name=='KB':
            s[i,k]=1
        elif name=='KR':
            s[i,2:6]=1
        s[i,[2+3*k,1-k,3+k]]=list(map(int,triplet[name]))
    v=s.copy()
    v[NAMES.index('R'),2+3*k]=0
    v[NAMES.index('V'),2+3*k]=1
    return s,v


def local_probe(k,p,errors):
    def probe(t,work,out,x,cuts,pool,z,audit):
        theta = np.abs(x[:,0]-x[:,1])<np.tan(np.pi/64)*p*(x[:,0]+x[:,1])
        np.testing.assert_array_equal(cuts[1:],np.cumsum(theta.sum(1)))
        np.testing.assert_array_equal(pool[0],x.transpose(1,0,2)[:,theta])
        assert np.all(abs(pool[:,0]-pool[:,1])<np.tan(np.pi/64)*p*(pool[:,0]+pool[:,1]))
        offsets = [0,1,63,255,511] if t in (8192,11776,12288,15872) else [31]
        for h in offsets:
            pre=work if h==0 else out[h-1]
            batches=np.tile(x[h],(4,1,1))
            batches[:,:,theta[h]]=pool[:,:,cuts[h]:cuts[h+1]]
            g=gradient(pre[:,0],batches)
            sm,sv=sources(k,z[h],t+h,g)
            i,j=np.indices(sm.shape)
            expected=adam(pre,g[sm,i,j],g[sv,i,j],t+h)
            err=np.max(np.abs(out[h]-expected),axis=(0,2))
            if np.max(err)>2e-12:
                raise AssertionError((t,h,err,np.unravel_index(abs(out[h]-expected).argmax(),expected.shape)))
            errors.append(err)
    return probe


def joint_laws():
    """Finite enumeration, conditional on three exchangeable gradient vectors."""
    def assignments(codes):
        return [[p[int(c)-1] for c in s] for p in permutations([1,2,3]) for s in codes]
    left=assignments(['111','123','123'])
    right=assignments(['113','121','122'])
    for i,j in product(range(3),repeat=2):
        target=Counter((r[i],r[j]) for r in left)
        assert target==Counter((r[i],r[j]) for r in right)
        if i!=j:
            assert sorted(target.values())==[2]*9
    assert sum(len(set(r))==1 for r in left)==6
    assert sum(len(set(r))==1 for r in right)==0
    print('M3/M2 all 9 pair laws equal given unordered pools; triples shared 6/18 vs 0/18')
    for d1,d2 in [(7,3),(2,9),(0,0)]:
        for high in (False,True):
            selected=[]
            for swap,x,y,tie in product([0,1],repeat=4):
                i,j=(2,3) if swap else (0,1)
                keep=(((d2>d1 if swap else d1>d2) or (d1==d2 and tie))==high)
                selected.append((i+x if keep else j-x,keep))
            assert Counter(i for i,c in selected)==Counter({k:4 for k in range(4)})
            assert sum(c for i,c in selected)==8
    print('Hi/Lo conditional exchangeability verified including fair ties')


def detach_check(w, seed):
    train=tiny._kernel()
    z=np.zeros((2,3,10))
    z[:,0]=w
    release=np.array([[1536,1536],[0,0]],np.int32)
    data=rng(seed,97).standard_normal((32,2,B))
    out=np.zeros((2,10))
    err=np.zeros(3)
    for t,x in enumerate(data):
        g=np.stack([gradient(z[:1,0],x[None],True)[0,0],gradient(z[1:,0],x[None])[0,0]])
        expected=adam(z,g,g,t)
        train(t,1,2,x,z,out,release)
        err=np.maximum(err,np.max(abs(expected-z),axis=(0,2)))
    assert max(err)<1e-13
    print('stock and literal detach 32 local PyTorch checks max errors W,m,v',err)


def devpilot(n):
    z=dict(np.load(TMP/'dev.npz'))
    build()
    joint_laws()
    errors=[]
    indices=[0,int(np.flatnonzero((z['k']==1)&(z['side']==-1))[0])]
    for i in indices:
        seed=int(z['seed'][i])
        w=tiny.initial(seed)
        detach_check(w,seed)
        data=np.random.default_rng(seed+3100000)
        duo=prefix(seed,w,data)
        np.testing.assert_array_equal(duo[0],z['state'][i])
        assert json.loads(z['rng'][i])==data.bit_generator.state
        k=z['k'][i]
        item=warm(seed,duo[0],NAMES,data=data,probe=local_probe(k,z['side'][i],errors))
        np.testing.assert_array_equal(item['warm'][0],z['endstate'][i,0])
        original=item['warm'][[0,3]]
        altered=exchange(original,k)
        for donor,recipient,changed in [(0,1,0),(1,0,1)]:
            a,b=original[recipient,0],altered[changed,0]
            def active(w):
                return w[2+3*k]*abs(w[k])+w[3+k]*max(0,np.sign(w[k])*w[1-k])
            assert abs(active(a)-active(b))<1e-12
        print('old start exact prefix and N warm',seed,'support all arms verified',
              sum(support(w)==sign_check(w) for w in item['warm'][:,0]))
        assert all(support(w)==sign_check(w) for w in item['warm'][:,0])
    print('full-batch autograd local steps',len(errors)*len(NAMES),'max W,m,v errors',np.max(errors,axis=0))
    if n:
        start=time.process_time()
        def one(i):
            return trial(z['seed'][i],z['state'][i],NAMES,swap=True)
        with ThreadPoolExecutor(2) as pool:
            rows=stack(list(pool.map(one,range(n))))
        print('timing development',n,'CPU/trial',(time.process_time()-start)/n,
              'all arrays',digest(*rows.values()),flush=True)
        subset=['N','S','T','Hi','Lo','I','IA','IC','IAC','M2','M3']
        a=trial(z['seed'][0],z['state'][0],subset,swap=True)
        for key in ('warm','snaps','late'):
            ix=[NAMES.index(m) for m in subset]
            if key=='late':
                ix+=list(range(len(NAMES),len(NAMES)+len(SWAPS)))
            np.testing.assert_array_equal(a[key],np.take(rows[key][0],ix,axis=-3 if key=='warm' else -2))
        print('single-start alternate mode list exact including transfer and recovery')


if __name__=='__main__':
    devpilot(4)
