"""Independent checks. Torch CPU double on archived FP32 arrays, no accuracy estimators."""
import sys
import subprocess
import torch as th
from experiment import *

th.set_num_threads(1)
th.set_num_interop_threads(1)


def tensor(z):
    return th.as_tensor(np.array(z,copy=True),dtype=th.float64)


def transform(w,i):
    rng = np.random.default_rng(2176800+i)
    ix = rng.permutation(16)
    s = np.exp(rng.uniform(-1.5,1.5,16))
    z = type(w)(w.Wi[ix]*s, w.Wh[ix][:,ix]*s[:,None]/s, w.Wo[:,ix]/s)
    return z,ix


def scaled(w,p,cal,i):
    v,ix = transform(w,i)
    left,A = intervention(w,p,cal,True)
    right,B = intervention(v,p,cal,True)
    assert ix[right['c']]==left['c'] and ix[right['j']]==left['j']
    np.testing.assert_array_equal(ix[forecast(v)],forecast(w))
    np.testing.assert_allclose(left['rank'][ix],right['rank'],rtol=1e-9,atol=1e-15)
    for key in A:
        np.testing.assert_array_equal(A[key],B[key],err_msg=key)
    return len(A)*len(p.x)


def torch_gate(w,p,cal):
    x = tensor(p.x)
    n = len(x)
    a,r,o = map(tensor,w)
    def rollout(v):
        h = th.zeros(len(v),16,dtype=x.dtype)
        out = [h]
        for u in v.T:
            h = th.relu(h@r.T + a*u[:,None])
            out.append(h)
        return th.stack(out)
    pulse = th.zeros(1,9,dtype=x.dtype)
    pulse[0,0]=1
    u = rollout(pulse)[1:,0]
    gamma = -(u@r.T)/a
    c = (gamma-1).square().mean(0).argmin().item()
    j = ((u*r[c]).square().mean(0)).argmax().item()
    h = rollout(x)
    donor = rollout(tensor(p.donor))
    native = (h[-1]@o.T).argmax(1)
    truth = x.argsort(1)[:,-2]
    counts,paths = intervention(w,p,cal,True)
    assert j==counts['j'] and c==counts['c']
    np.testing.assert_array_equal(native,paths['base'])
    np.testing.assert_array_equal(truth,p.y)
    np.testing.assert_array_equal((donor[-1]@o.T).argmax(1),paths['future'])
    levels,two,mid,bin_,maximum = [],[],[],[],[]
    zero = th.zeros(n,dtype=x.dtype)
    for t in range(10):
        prefix = x[:,:t].relu()
        if t==0:
            for stack in (levels,two,mid,bin_,maximum):
                stack.append(zero)
            continue
        m,k = prefix.max(1)
        mask1 = th.nn.functional.one_hot(k,num_classes=t).double()
        s,b = (prefix*(1-mask1)).max(1)
        mask2 = th.nn.functional.one_hot(b,num_classes=t).double()
        pred = gamma[t-1-k,c]
        levels.append(s+(m-s)*pred)
        maximum.append(m)
        def threshold(z):
            return -(rollout(z)[-1]@r[c])/a[c]
        two.append(threshold(m[:,None]*mask1+s[:,None]*mask2))
        eq = threshold(mask1+mask2)
        half = threshold(mask1+.5*mask2)
        bin_.append(pred*(m-s)+eq*s)
        mid.append(th.where(2*s<=m,(m-2*s)*pred+2*s*half,2*(m-s)*half+(2*s-m)*eq))
    total = 0
    for key,levels0 in [('maximum',maximum),('pulse',levels),('two',two),('binary',bin_),('mid',mid)]:
        q = h[0].clone()
        for v,f in zip(x.T,levels0):
            z = q@r.T + a*v[:,None]
            z[:,c] = a[c]*(v-f)
            q = z.relu()
        np.testing.assert_array_equal((q@o.T).argmax(1),paths[key],err_msg=key)
        total += n
    for role in ('row','edge'):
        h9 = h[-2].clone()
        if role=='edge':
            h9[:,j] = donor[-2,:,j]
        else:
            h9 = donor[-2]
        q = h[-1].clone()
        q[:,c] = (h9@r[c]+a[c]*x[:,-1]).relu()
        pred = (q@o.T).argmax(1)
        np.testing.assert_array_equal(pred,paths[role+'/actual'])
        z = h[-2]@r[c]+a[c]*x[:,-1]
        coeff = u@r[c] if role=='row' else u[:,j]*r[c,j]
        q[:,c] = (z+coeff[p.lag]*tensor(p.step)).relu()
        forecast = (q@o.T).argmax(1)
        np.testing.assert_array_equal(forecast,paths[role+'/pulse'])
        np.testing.assert_array_equal(choices(native.numpy(),pred.numpy(),forecast.numpy(),p.y),counts[role+'/pulse'][:15])
        total += 2*n
    true = ((donor[-2]-h[-2])*r[c]/a[c]).square().mean(0)
    np.testing.assert_allclose(true,counts['rank'],rtol=1e-9,atol=1e-14)
    return total


def torch_shift(w,p,cal,seed):
    score,paths = shifts(w,p,cal,seed,True)
    a,r,o = map(tensor,w)
    x = tensor(p.x)
    def run(v,state=None):
        h = state if state is not None else th.zeros(len(x),16,dtype=x.dtype)
        for u in v.T:
            h = th.relu(a*u[:,None]+h@r.T)
        return h
    h = run(x[:,:7])
    sparse = th.zeros_like(x[:,:7])
    m,j = x[:,:7].topk(2)
    sparse.scatter_(1,j,m.relu())
    old = run(sparse)
    count = []
    for sign in (-1,1):
        seq = x.clone()
        seq[:,:7] = th.roll(seq[:,:7],sign,dims=1)
        actual = (run(seq)@o.T).argmax(1)
        truth = seq.argsort(1)[:,-2]
        pair = run(th.roll(sparse,sign,dims=1))
        guess = (run(seq[:,7:],h+pair-old)@o.T).argmax(1)
        for name,y in [('target',actual),('truth',truth),('top2',guess)]:
            np.testing.assert_array_equal(y,paths[sign][name],err_msg=name)
        count.append(choices(paths[sign]['base'],actual.numpy(),guess.numpy(),p.y,truth.numpy()))
    np.testing.assert_array_equal(np.sum(count,0),score['top2'][:15])
    return 2*len(p.x)


def torch_marker(w,p,ids):
    a,r,o = map(tensor,w)
    x = tensor(p.x)
    maximum = th.cat((th.zeros_like(x[:,:1]),th.cummax(x[:,:9],1).values.relu()),1)
    inc = (x-maximum).relu()
    h = th.zeros(len(x),16,dtype=x.dtype)
    er = th.zeros(16,dtype=x.dtype)
    ec = th.zeros_like(er)
    d = h.clone()
    for t,v in enumerate(x.T):
        level = -(h@r.T)/a
        er += (level-maximum[:,t,None]).square().mean(0)
        if t<9:
            d = th.relu(d@r.T+tensor(p.donor[:,t,None])*a)
        else:
            movement = (d-h).square().mean(0)*r.square()
        h = th.relu(h@r.T+v[:,None]*a)
        ec += (h/a-inc[:,t,None]).square().mean(0)
    v = markers(w,p,ids)
    np.testing.assert_allclose((er/10).sqrt(),v['gate_rmse'],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose((ec/10).sqrt(),v['inc_rmse'],rtol=1e-10,atol=1e-10)
    np.testing.assert_array_equal(movement.argmax(1),v['edge'])
    np.testing.assert_array_equal((h@o.T).argmax(1),v['base'])
    assert er.argmin().item()==v['E'] and ec.masked_fill(a<=0,float('inf')).argmin().item()==v['Ep']
    return len(p.x)


def audit(dev=False,start=0,count=16):
    if dev:
        v = data(CACHE/'dev.npz')
        w = v['w'][:,0,-1]
        ix = v['ids']
    else:
        w = native_array()
        ix = sites(w[:,GRID.index(CUT)])
        w = w[:,-1]
    total = np.zeros(4,int)
    for i in range(start,start+count):
        model = unpack(w[i])
        p = Panel(DEV+905+i if dev else 2171000+i,1024)
        cal = gaussian(DEV+935+i if dev else 2174000+i,2048)
        sham = DEV+985+i if dev else 2175000+i
        total += [torch_gate(model,p,cal),torch_marker(model,p,ix[i]),torch_shift(model,p,cal,sham),scaled(model,p,cal,i)]
        if (i+1)%16==0:
            print('through',i,'CPU',round(process_time(),2))
    print('start',start,'n',count,'exact gate choices, marker, h7 shift, rescale/permute path checks',total)


if __name__=='__main__':
    audit(sys.argv[1]=='dev',*map(int,sys.argv[2:]))
