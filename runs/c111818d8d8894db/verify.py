"""Independent checks for the forecasts and interventions."""
from copy import deepcopy
import time
import numpy as np
import torch
from az import field, response, zoo
import clamp
from design import SIGNS, make, permute, direct, prepare, predict
from pulse import CACHE,B,D,N,T,AGES,seed,read,save,restore,data,panel,kernel,path,projected_noise,digest
from trials import train,delta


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
