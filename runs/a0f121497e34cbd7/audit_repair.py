"""Independent FP64 Torch replication of the single-partner intervention and its controls."""
from report import *
import torch as th
th.set_num_threads(1)
th.set_num_interop_threads(1)


def reflect_cpu(i):
    x = th.tensor(gaussian([2176972,i],8192))
    (hi,lo),(idx,_) = (z.T for z in x[:,:9].topk(2))
    # Conditional survival probability is reflected inside [0,S(lo)].
    rev = -th.special.ndtri(th.special.ndtr(-lo)-th.special.ndtr(-hi))
    donor = x.clone()
    donor[th.arange(len(x)),idx] = rev
    return x,donor,8-idx


def forward_cpu(w,c,x,donor):
    a,r,o = map(th.tensor,w)
    h = th.zeros((len(x)*2+1,16),dtype=x.dtype)
    pulse = []
    impulse = th.zeros(1,9,dtype=x.dtype)
    impulse[0,0] = 1.
    for v in th.cat((x[:,:9],donor[:,:9],impulse)).T:
        h = th.relu(v[:,None]*a+h@r.T)
        pulse.append(h[-1])
    h,g = h[:-1].chunk(2)
    z = x[:,-1:]*a+h@r.T
    idx = (z.relu()@o.T).argmax(1)
    def answer(change):
        v = z.relu()
        v[:,c] = th.relu(x[:,-1]*a[c]+g@r[c]-a[c]*change)
        return (v@o.T).argmax(1)
    return idx,answer,-(g-h)*r[c]/a[c],-th.stack(pulse)*r[c]/a[c]


def check(n,f,lag,s,z,i,b,y):
    shift = f[3]-n[3]
    impact = f[2]-n[2]
    candidate = shift*shift[:,s,None].sign()
    candidate[:,s] = float('inf')
    who = candidate.argmin(1)
    coef = (-shift[:,s]/shift[th.arange(9),who]).nan_to_num(0.,0.,0.).clip(0,1)
    np.testing.assert_allclose(coef,z['lam'][i,b],rtol=1e-9,atol=1e-11)
    # At zero dosage the address can be arbitrary.
    np.testing.assert_array_equal(who[coef>0],z['partner'][i,b][coef.numpy()>0])
    mov = impact[:,s]
    partner = impact[th.arange(len(lag)),who[lag]]*coef[lag]
    for h,ref in enumerate((n,f)):
        sign = 1-2*h
        target = ref[1](0.)
        bad = ref[1](sign*mov)
        correct = ref[1](sign*(mov+partner))
        alt = ref[1](sign*(mov+impact[:,z['sites'][i,b,1]]))
        changed = bad!=target
        wrong = target!=y
        new = wrong&(ref[0]==y)
        for key,act in [('pulse',correct),('whole',alt)]:
            ok = act==target
            counts = [changed.sum(),(changed&ok).sum(),(~changed&~ok).sum(),ok.sum(),wrong.sum(),
                      (wrong&changed).sum(),(wrong&changed&ok).sum(),(wrong&ok).sum(),
                      new.sum(),(new&changed).sum(),(new&changed&ok).sum(),(new&ok).sum(),
                      (act==y).sum(),(bad==y).sum(),(target!=ref[0]).sum()]
            expected = z[str(h)+'/'+key][i,b]
            np.testing.assert_array_equal(counts,expected[1:16],err_msg=f'{i} {b} {h} {key}')


def audit(age,size):
    z = data(HERE/f'dose{age}.npz')
    idx = data(HERE/'active.npz')['ids']
    w = paired_array(age)
    for i in range(size):
        x,donor,lag = reflect_cpu(i)
        c,j,k,_ = idx[i]
        y = x.argsort(1)[:,-2]
        n = forward_cpu(unpack(w['N'][i]),c,x,donor)
        for b,(arm,s) in enumerate((('J',j),('K',k))):
            f = forward_cpu(unpack(w[arm][i]),c,x,donor)
            check(n,f,lag,s,z,i,b,y)
        if (i+1)%32==0:
            print('age',age,'through',i,'CPU',round(process_time(),2))
    print('Independent Torch delay, site, dose and all mistake/recovery counts exact at',age,'on',size,'starts',size*8192*2*2,'directed swaps per rule')


def strata(age,repeat):
    z = data(HERE/('dose'+str(age)+('_repeat' if repeat else '')+'.npz'))
    n = len(z['lam'])
    ids = data(HERE/'active.npz')['ids'][:n]
    w = paired_array(age)
    vals = []
    for i,row in enumerate(ids):
        item = []
        c = row[0]
        for k in ('N','J','K'):
            net = unpack(w[k][i])
            a = net.Wi[c]
            g = impulse.pulse(net)[0]
            cp = selected(g,net.Wi)[1]
            item.append((a,cp==c,np.sqrt(((g[c]-1)**2).mean())))
        vals.append(item)
    vals = np.array(vals)
    aa = vals[:,:,0]
    active = (vals[:,1:,1]*vals[:,0:1,1]).astype(bool)
    positive = (aa[:,1:]>0)&(aa[:,:1]>0)
    strength = np.minimum(abs(aa[:,1:]),abs(aa[:,:1]))
    # All starts enter the aggregate. Strata diagnose sensitivity and treatment-dependent roles.
    v = z['0/pulse']
    full = z['0/whole']
    norm = np.sqrt(v[:,:,16]/v[:,:,0])
    top = np.unravel_index(norm.argmax(),norm.shape)
    print('Age',age,'repeat',repeat,'starts',n,'RMS dose p0/25/50/75/95/99/100',np.quantile(norm,[0,.25,.5,.75,.95,.99,1]))
    print('largest',FIRST+top[0],('J','K')[top[1]],'a, stable and pulse RMSE for N,J,K',vals[top[0]],'fraction SSE',v[top][16]/v[:,:,16].sum())
    print('group | arms disruption gross new-damage net/disrupted error hit new error hit whole net/disrupted dose median / RMS')
    groups = {'all':np.ones_like(active),'both c+':active,'changed c+':~active,
              'positive':positive,'other sign':~positive,'min |a| <.1':strength<.1,
              'min |a| >=.1':strength>=.1,'pulse RMS <.25':(np.maximum(vals[:,:1,2],vals[:,1:,2])<.25),
              'drop largest norm':norm<norm.max()}
    for tag,sel in groups.items():
        if not sel.any(): continue
        a,b = v[sel].sum(0),full[sel].sum(0)
        print(tag,sel.sum(),*a[1:4].astype(int),fmt((a[2]-a[3])/a[1],a[7]/a[6],a[11]/a[10],
                   (b[2]-b[3])/b[1],np.median(norm[sel]),np.sqrt(a[16]/a[0])))
        if tag in ('both c+','changed c+','drop largest norm'):
            u = (v*sel[:,:,None]).sum(1)
            show('net/disrupted '+tag,ratio(u[:,2]-u[:,3],u[:,1]))


if __name__=='__main__':
    if sys.argv[1]=='report':
        for t in (STOP,END):
            for r in (False,True):
                strata(t,r)
    else:
        audit(*map(int,sys.argv[1:]))
