"""Independent checks for the forecasts and interventions."""
from copy import deepcopy
import time
import numpy as np
import torch
from az import field, response, zoo
import clamp
from design import make, permute, direct
from pulse import CACHE,B,D,N,T,AGES,seed,read,save,data,panel,kernel,projected_noise,digest


def compare(b,i,age,fore,repeat=False):
    q = b['V'][:,0]
    G = b['G2' if repeat else 'G']
    rms = np.sqrt(b['val'][0]/B)
    for name,(rate,signs,add) in make(b,age,repeat).items():
        f = direct(G,signs,add)
        np.testing.assert_allclose(f.sum(0),0.,atol=1e-12)
        if signs is not None:
            a = permute(signs)
            c = permute(-signs)
            np.testing.assert_array_equal(np.sort(a),np.arange(T))
            np.testing.assert_array_equal(a^1,c)
            diff = (G[a]-G[c])*.5
            if add is not None:
                diff += add
            np.testing.assert_array_equal(f,diff)
        else:
            power = np.linalg.norm(f)/np.sqrt(T)
            np.testing.assert_allclose(power/rms,{'Fbig':2.,'Fsmall':.25}.get(name,1.))
        np.testing.assert_allclose(kernel(b['val'][0],age,rate)@(f@q), fore[name+'y'][-1], atol=1e-12)
        if name+'_H' in fore:
            np.testing.assert_allclose(fore[name+'_H']@q,fore[name+'y'],atol=1e-12)
    np.testing.assert_allclose(abs(fore['Fcutdose']),abs(fore['Fshamdose']),atol=1e-14)
    if not repeat:
        np.testing.assert_allclose(abs(fore['FRdose']),abs(fore['FPdose']),atol=1e-14)
    np.testing.assert_allclose(fore['FQy'][-1],0.,atol=1e-12)
    # Constant-step closed form against direct recurrence, and full 432-space response.
    lam = b['val'][0]
    eta = response.rates(D,age,1)[0]
    omega = np.arccos((1.9-.1*eta*lam)/(2*np.sqrt(.9)))
    impulse = [0.,-.1*eta]
    for _ in range(1,T):
        impulse.append((1.9-.1*eta*lam)*impulse[-1]-.9*impulse[-2])
    j = np.arange(1,T+1)
    np.testing.assert_allclose(impulse[1:],-.1*eta*.9**((j-1)/2)*np.sin(j*omega)/np.sin(omega),atol=1e-13)
    f = direct(G,fore['FAorder'],None)
    A = (b['V']*b['val'])@b['V'].T
    z = u = np.zeros_like(q)
    for j,eta in enumerate(response.rates(D,age,T)):
        u = .9*u+.1*(f[j]+A@z)
        z = (1-.001*eta)*z-eta*u/(1-.9**(age+j+1))
        np.testing.assert_allclose(fore['FA_H'][j],z,atol=1e-12)


def autograd(b,i):
    x = torch.tensor(panel(i,9,4))
    w = torch.tensor(b['root'][0],requires_grad=True)
    def logits(w):
        a,r,o = w.split([16,256,160])
        h = torch.zeros(len(x),16,dtype=x.dtype)
        for token in x.T:
            h = (h@r.view(16,16).T+token[:,None]*a).relu()
        return h@o.view(10,16).T
    J = torch.autograd.functional.jacobian(logits,w).detach()
    p = logits(w).detach().softmax(1)
    g = p.clone()
    g[torch.arange(len(x)),x.argsort(1)[:,-2]] -= 1.
    d = b['s']*b['V'][:,0]
    target = (g*(J@torch.tensor(d))).sum(1).numpy()
    from switches import directional_logits
    _,tangent = directional_logits(b['root'][0],x.numpy(),[d])
    np.testing.assert_allclose(tangent[0],(J@torch.tensor(d)).numpy(),atol=1e-10)
    model = field.unpack(b['root'][0],D,N)
    np.testing.assert_allclose(projected_noise(model,x.numpy(),d),[target.mean(),target.var()/B],rtol=1e-10)
    H,K = response.curvature(model,x.numpy())
    for a,mat in ((p,H),(torch.ones_like(p)/N,K)):
        C = torch.diag_embed(a)-a[:,:,None]*a[:,None,:]
        ref = (J.transpose(1,2)@C@J).mean(0).numpy()
        np.testing.assert_allclose(mat,ref,atol=2e-11,rtol=1e-10)


def preflight():
    from run import freeze,trials
    i = -1
    t = time.process_time()
    for age,parts in freeze(i):
        b,f,f2 = parts
        for key,v in zip(('bank','pred','pred2'),parts):
            save(key,i,age,v)
        autograd(b,i)
        compare(b,i,age,f)
        compare(b,i,age,f2,True)
        pilot = read('pilot',i,age) if (CACHE/f'pilot_{i}_{age}.npz').exists() else None
        if pilot is not None:
            for k,v in pilot.items():
                np.testing.assert_array_equal(v,b[k])
        print('checked dev geometry',age,digest(b),digest(f),digest(f2),time.process_time()-t)
    t = time.process_time()
    for age,parts in trials(i):
        b,f = read('bank',i,age),read('pred',i,age)
        for key,v in zip(('trial','trial2','clamp'),parts):
            save(key,i,age,v)
        a = clamp.run(i,age,b,f,check=True)
        for name in ('FP','FQ'):
            np.testing.assert_array_equal(a[name],parts[0][name][:,:T])
        np.testing.assert_allclose(abs(a['axis']),abs(a['sham']),atol=1e-14)
        print('checked dev train',age,*map(digest,parts),time.process_time()-t)


def alternate_kernel(age,lam,factor=1.):
    """Eliminate momentum explicitly. One column for each possible unit pulse."""
    old = now = np.zeros(T)
    gain0,decay0 = 1.,1.
    for k in range(T):
        t = age+k
        eta = factor*(.04/np.sqrt(D))*min(1.,t/16384)*max(.01,.01**(t/524288))
        gain = eta/(1-.9**(t+1))
        decay = 1.-.001*eta
        nxt = (decay-.1*gain*lam)*now+.9*gain/gain0*(now-decay0*old)
        nxt[k] -= .1*gain
        old,now,gain0,decay0 = now,nxt,gain,decay
    return now


def frequency_check(b,p,age):
    lam,q = b['val'][0],b['V'][:,0]
    for code,factor in [('F',1.),('H',.5)]:
        h = alternate_kernel(age,lam,factor)
        np.testing.assert_allclose(h,p[code+'h'],atol=2e-15)
        H = np.fft.rfft(h)
        k = np.argmax(abs(H[1:-1]))+1
        assert p[code+'k']==k
        alpha = 2*np.pi*np.arange(T)*k/T+np.angle(H[k])
        pulse = np.sqrt(2*lam/B)*np.outer(np.cos(alpha),q)
        np.testing.assert_allclose(pulse,p[code+'Pdose'],atol=5e-13)
        expected = np.sqrt(2*lam/B)*abs(H[k])
        np.testing.assert_allclose(p[code+'Py'][-1],expected,atol=1e-13)
        G = b['G']@q
        direct = .5*(G[::2]-G[1::2])*(h[::2]-h[1::2])
        np.testing.assert_array_equal(p[code+'Aorder'],np.sign(direct))
        np.testing.assert_allclose(p[code+'Ay'][-1],sum(abs(direct)),atol=1e-13)


def stiffness(i,b,p,r,c):
    from scipy.special import logsumexp
    from scipy.stats import qmc
    from scipy.special import ndtri
    q,s = b['V'][:,0], b['s']
    a,lam = float(b['radius']),b['val'][0]
    h = c['axis']
    x = ndtri(qmc.Sobol(N,scramble=True,seed=1906201 if i>=0 else 1918921).random_base2(12))
    y = x.argsort(1)[:,-2]
    def loss(w):
        ai,R,O = field.unpack(w,D,N)
        z = np.zeros((len(x),D))
        for t in x.T:
            z = (z@R.T+t[:,None]*ai).clip(min=0.)
        l = z@O.T
        return (logsumexp(l,axis=1)-l[np.arange(len(y)),y]).mean()
    def curv(w):
        return (loss(w+a*q*s)+loss(w-a*q*s)-2*loss(w))/(a*a*lam)
    ref = c['native'][-1]
    base = curv(ref)
    norm = np.linalg.norm(b['even'][1:])
    out={'B0':base}
    for j,k in enumerate(('FP','FQ')):
        def mid(w):
            z = (w[:,T-1].mean(0)-ref)/s
            return z-q*(q@z)
        z = mid(r[k])
        sham = z*np.sign(h*c['sham'])
        np.testing.assert_array_equal(abs(z),abs(sham))
        out[k+'.B'] = curv(ref+s*z)-base
        out[k+'.Bsham'] = curv(ref+s*sham)-base
        out[k+'.BC'] = curv(ref+s*mid(c[k+'C']))-base
        out[k+'.Bcond'] = (2*norm/lam)*(z@h)
        out[k+'.Bblind'] = (2*norm/lam)*p['mid'][-1,j]
    return out


def alternate_choices(i,r,b,p,age,observed):
    """Different evaluator: batches of CPU Torch tensors, same rows plus independent panel."""
    from metrics import panel
    x0,y0 = panel(i<0)
    x1,y1 = panel(i<0,True)
    x = torch.tensor(np.vstack((x0,x1)))
    y = torch.tensor(np.concatenate((y0,y1)))
    n = len(x0)
    def answer(w):
        a,R,O = torch.tensor(w).split((D,D*D,N*D))
        h = torch.zeros((len(x),D),dtype=x.dtype)
        for token in x.T:
            h = torch.relu(torch.nn.functional.linear(h,R.reshape(D,D))+torch.outer(token,a))
        scores = torch.nn.functional.linear(h,O.reshape(N,D))
        return scores.argmax(1),torch.nn.functional.cross_entropy(scores,y,reduction='none')
    out = {}
    maximum = 0.
    for key in ('FP','FQ','FA','FN','FB','Fcut','Fsham','Ftune','Fzero'):
        (u,l),(v,m) = (answer(w) for w in r[key][:,T-1])
        diff = u!=v
        assert diff[:n].sum().item()==round(n*observed[key+'.chg'])
        assert ((u[:n]==y[:n])&diff[:n]).sum().item()==round(n*observed[key+'.fix'])
        assert ((v[:n]==y[:n])&diff[:n]).sum().item()==round(n*observed[key+'.break'])
        maximum=max(maximum,abs(((l[:n]+m[:n])*.5).mean().item()-observed[key+'.ce']))
        out[key+'.chg'] = diff[n:].double().mean().item()
        out[key+'.ce'] = ((l[n:]+m[n:])*.5).mean().item()
        if key in ('FP','FA'):
            for variant in ('H','none'):
                pred,_ = answer(r[key][1,T-1]+2*b['s']*p[key+'_'+variant][-1])
                actual = (u==pred)&diff
                ask = pred!=v
                assert actual[:n].sum().item()==round(n*observed[key+'.'+variant+'.hit'])
                assert ask[:n].sum().item()==round(n*observed[key+'.'+variant+'.ask'])
                out[key+'.'+variant+'.hit']=actual[n:].double().mean().item()
                out[key+'.'+variant+'.ask']=ask[n:].double().mean().item()
    out['max_ce_error']=maximum
    return out


def recount(b,p,r,c,observed):
    q,s=b['V'][:,0],b['s']
    for arm in ('FA','FP','FQ','FB','FN','Ftune','Fzero','FC','FW','Fcut','Fsham'):
        y = ((r[arm][0,T-1]-r[arm][1,T-1])@(q/s))*.5
        np.testing.assert_allclose(observed[arm+'.y'],y,atol=1e-14)
    for j,arm in enumerate(('FP','FQ')):
        for label,w in [('',r[arm]),('C.',c[arm+'C']),('S.',c[arm+'S']),
                        ('VC.',c[arm+'VC']),('VS.',c[arm+'VS'])]:
            y = (w[0,:T]-w[1,:T])@(q/s)*.5
            err = np.linalg.norm(y-p[arm+'y'])**2
            np.testing.assert_allclose(observed[arm+'.'+label+'err'],err,atol=1e-14)
            if not label:
                err = np.linalg.norm(y-p['joint'][:,j])**2
                np.testing.assert_allclose(observed[arm+'.joint.err'],err,atol=1e-14)


def audit(lo,hi):
    import csv
    from pulse import ROOT
    from score import Study,fmt
    t = time.process_time()
    source = ROOT/'seeds.tsv' if (lo,hi)==(0,128) else CACHE/f'seeds_{lo}_{hi}.tsv'
    with source.open() as f:
        raw = {(int(row['seed']),int(row['age'])):row for row in csv.DictReader(f,delimiter='\t')}
    rows=[]
    for i in range(lo,hi):
        for age in AGES:
            b,p,r,c = (read(key,i,age) for key in ('bank','pred','trial','clamp'))
            observed = {k:float(v) for k,v in raw[seed(i,0),age].items() if v and v!='NA'}
            frequency_check(b,p,age)
            recount(b,p,r,c,observed)
            compare(b,i,age,p)
            if i in (lo,(lo+hi)//2,hi-1):
                autograd(b,i)
            out = alternate_choices(i,r,b,p,age,observed)
            if age==4096:
                out.update(stiffness(i,b,p,r,c))
            rows.append(dict(seed=seed(i,0),age=age,**out))
        if i==lo or (i+1)%16==0:
            print('checks through',i,'CPU seconds',time.process_time()-t,flush=True)
    print('Eliminated-momentum impulse, DFT, frozen pair gradients, actual q effects, clamp errors verified.')
    print('Torch FP64 answer-count checks',len(rows)*9,'of',len(rows)*9,'max CE difference',
          max(r['max_ce_error'] for r in rows))
    for age in AGES:
        s=Study([r for r in rows if r['age']==age])
        print('Independent 4096-row panel',age)
        for name in ('FP','FQ','FA','FN','FB','Fcut','Fsham','Ftune','Fzero'):
            print(name,fmt(s.avg(name+'.chg')),fmt(s.avg(name+'.ce')))
        for name in ('FP','FA'):
            print('conditional F1',name,fmt(s.f1(name,'H')),fmt(s.f1(name,'none')))
    print('Loss secant at 4096, normalized by initial top curvature. Independent Sobol, across FP/Q.')
    print('B0',fmt(s.avg('B0')))
    for k in ('B','Bsham','BC','Bcond','Bblind'):
        print(k,fmt(.5*s.total(('FP','FQ'),'.'+k)))
    for k in ('Bcond','Bblind'):
        y = np.stack([s.d[arm+'.B'] for arm in ('FP','FQ')])
        pred = np.stack([s.d[arm+'.'+k] for arm in ('FP','FQ')])
        print(k,'sign',fmt(s.avg((y*pred>0).mean(0))),
              'MAE',fmt(s.avg(abs(y-pred).mean(0))),
              'vs zero',fmt(s.avg(abs(y).mean(0))),
              'vs in-sample mean',fmt(s.avg(abs(y-y.mean()).mean(0))))
    target = ROOT/'audit.tsv' if (lo,hi)==(0,128) else CACHE/f'audit_{lo}_{hi}.tsv'
    with target.open('w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[-1].keys(),restval='NA',delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('audit CPU seconds',time.process_time()-t)


def continuity(i,age,original,bank,p):
    """Resume original, never-restored optimizer and compare actual N,A,FP,HN."""
    native = read('trial',i,age)
    rows = data(i,2,T+64)
    for key in ('FN','FA','HN'):
        state = deepcopy(original)
        if key=='HN':
            state[2].base_lrs[0] *= .5
            state[1].param_groups[0]['lr'] *= .5
        if key=='FA':
            order = np.arange(T)
            for j in range(T//2):
                if p['FAorder'][j] < 0:
                    order[2*j:2*j+2] = [2*j+1,2*j]
        else:
            order = np.arange(T)
        for t,j in enumerate(order):
            zoo.update(state,*rows[j])
            np.testing.assert_array_equal(zoo.flat(state[0]),native[key][0,t])
        np.testing.assert_array_equal(zoo.snapshot(state)[1:],native[key+'mv'][0])
    independently = clamp.run(i,age,bank,p,check=True)
    for arm in ('FP','FQ'):
        np.testing.assert_array_equal(native[arm][:,:T],independently[arm])
    print('Original optimizer N,A,half N and custom step FP,FQ exact',seed(i,0),age)


def replay_extra(i):
    """Regenerate the independent-stream checks and compare the public per-start data."""
    import csv
    import cross, curvature, phase, switches
    from pulse import ROOT
    def reference(name,age=None):
        with (ROOT/(name+'.tsv')).open() as f:
            return next(row for row in csv.DictReader(f,delimiter='\t')
                        if int(row['seed'])==seed(i,0) and (age is None or int(row['age'])==age))
    def same(result,target):
        assert result.keys()==target.keys()
        for k,v in result.items():
            assert float(v)==float(target[k]),(i,k,v,target[k])
    b = read('bank',i,4096)
    d = cross.design(i,b)
    assert digest(d)==digest(read('cross',i,4096))
    raw = reference('cross')
    same(cross.trial(i,b,d),raw)
    same(curvature.audit(i,raw),reference('curvature'))
    for age in AGES:
        same(switches.audit_one(i,age),reference('switches',age))
    with np.load(CACHE/'phase_0_128.npz') as f:
        saved = {k:f[k][i] for k in ('angles','curves','neighbor')}
    same(phase.measure(i,b,saved['angles'],saved['curves'],saved['neighbor']),reference('phase'))
    print('Replayed cross, curvature, switch and dose checks exactly',seed(i,0))
