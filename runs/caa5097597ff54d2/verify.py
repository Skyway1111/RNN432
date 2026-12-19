"""Independent CPU Torch evaluation. Use raw iid normals for the repeated G measurement."""
from time import process_time
import sys

import numpy as np
from scipy.special import erfc, ndtr
import torch
from torch.nn.functional import linear

from probe import CACHE, DEV, TEST, HERE, STEPS, archive, Panel
from destinations import draw, make, probabilities, HOLD_N, SEED_H, MODELS
from forecast import STATE, load

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
REPEAT_N = 131072
IID = 5112000


def run_model(w, x):
    a,r,o = torch.as_tensor(w).split((16,256,160))
    h = torch.zeros((len(x),16),dtype=torch.float64)
    for u in torch.as_tensor(x).unbind(1):
        h = torch.relu(linear(h,r.view(16,16))+u[:, None]*a)
    return linear(h,o.view(10,16)).numpy()


def torch_choices(ids, weights, seed, n):
    out = []
    for i,ws in zip(ids,weights):
        x, order = draw(i,n,seed)
        orig = np.stack([run_model(w,x).argmax(1) for w in ws])
        inverse = order.argsort(1)
        out.append(inverse[np.arange(n),orig])
    return np.stack(out)


def contribution(x):
    """Reconstruct the two entries from the change in posterior mass on the true answer."""
    rows = np.arange(len(x))
    b,a = x[:,:-1].argsort(1)[:,-2:].T
    winner = x.argsort(1)[:,-2]
    m = x[rows,a]
    s = x[rows,b]
    earlier_a = .5*erfc(m/np.sqrt(2))
    earlier_b = .5*erfc(-s/np.sqrt(2))
    value = ((winner==a)-earlier_a)-((winner==b)-earlier_b)
    return a,b,value*.5


def iid(i,ws,n):
    rng = np.random.default_rng(IID+i)
    moments = np.zeros((2,len(ws)))
    for first in range(0,n,16384):
        x = rng.standard_normal((min(16384,n-first),10))
        a,b,v = contribution(x)
        for j,w in enumerate(ws):
            y = run_model(w,x).argmax(1)
            c = np.where(y==a,v,np.where(y==b,-v,0))
            moments[:,j] += c.sum(), c@c
    g = moments[0]/n
    se = np.sqrt((moments[1]/n-g*g)/(n-1))
    return np.stack([g,se])


def replay(i,ws):
    """Recover G and K from the full old logits without reusing the gate calculation."""
    p = Panel(5110000+i)
    n = len(p.m)
    den = p.mass[0]*p.mass[1]
    values = []
    for w in ws:
        g = 0.
        d = []
        for v,mass in zip(p.last,p.mass):
            x = np.column_stack([p.p, np.tile(v,2)])
            z = run_model(w,x)
            y = z.argmax(1)
            a,b,s = contribution(x)
            g += np.mean(np.tile(mass,2)*np.where(y==a,s,np.where(y==b,-s,0)))
            d.append(z[:n,:9]-z[n:,:9])
        change = (d[0]-d[1])*den[:,None]
        k = np.zeros((9,9))
        np.add.at(k,p.a[0],change)
        np.add.at(k,p.b[0],-change)
        k -= k.mean(1,keepdims=True)
        cos = k.trace()/(np.sqrt(8)*np.linalg.norm(k))
        values.append([g,cos])
    return np.array(values)


def refit():
    """Alternative least squares solve by augmenting the design, independent of ridge()."""
    dev,names = load('develop')
    start = np.load(HERE/'sealed.npz')
    mask = [names.index(key) for key in STATE]
    train = dev[:,:,mask]
    guess = start['start'][:,mask]
    def transform(g):
        g[:,0] = np.sqrt((41/220 - g[:,0]).clip(0))
        return g
    guess = transform(guess)
    target = np.column_stack([dev[:,j:,0].min(1)>=123/880 for j in range(1,7)])
    out, cdf = [], []
    train[:,:,0] = np.sqrt(np.maximum(41/220-train[:,:,0],0))
    for j in range(6):
        x = train[:,j]
        a = x.mean(0)
        b = x.std(0)+1e-12
        design = np.column_stack([np.ones(len(x)),(x-a)/b])
        augmented = np.vstack([design, np.diag([0]+[2]*6)])
        y = np.column_stack([train[:,j+1], target[:,j]])
        coef = np.linalg.lstsq(augmented,np.vstack([y,np.zeros((7,7))]),rcond=None)[0]
        q = np.column_stack([np.ones(len(guess)),(guess-a)/b]) @ coef
        guess = q[:,:6]
        g = 41/220-guess[:,0].clip(0)**2
        out.append(g)
        cdf.append((q[:,-1]+ndtr((g-123/880)/(.012 if j<3 else .015)))/2)
    full = np.stack([np.array(out).T, np.maximum.accumulate(np.clip(np.array(cdf).T,0,1),axis=1)],2)
    locked = start['forecast'][start['names'].tolist().index('clock')]
    np.testing.assert_allclose(full,locked,atol=1e-12,rtol=1e-12)
    print('augmented least squares clock max absolute difference',np.abs(full-locked).max())


def check_choices():
    """Re-evaluate primary roles in real position order, then use ||p||²+1−2p[y]."""
    stored = np.load(CACHE/f'choices-{SEED_H}.npz')
    weights = archive(TEST,np.arange(7))
    fits = dict(np.load(CACHE/'fits.npz'))
    errors = []
    ties = 0
    for k in range(0,len(TEST),4):
        block = TEST[k:k+4]
        ws = weights[k:k+4]
        state = make(block,ws[:,0],'start',HOLD_N)
        inputs, idx = map(np.stack,zip(*(draw(i,HOLD_N) for i in block)))
        inverse = idx.argsort(-1)
        correct = idx[:,:,0]
        for t in range(6):
            z = np.stack([run_model(w,x) for w,x in zip(ws[:,t+1],inputs)])
            ties += np.sum((z==z.max(-1,keepdims=True)).sum(-1)>1)
            choice = z.argmax(-1)
            fail = choice!=correct
            for method in ('clock','local','logits'):
                p = np.take_along_axis(probabilities(state,fits,t,method),inverse,axis=2)
                def losses(distribution):
                    matched = np.take_along_axis(distribution,choice[:,:,None],axis=2)[:,:,0]
                    return 1+(distribution*distribution).sum(2)-2*matched
                full = losses(p).sum(1)
                np.put_along_axis(p,correct[:,:,None],0.,axis=2)
                conditional = p/p.sum(2,keepdims=True)
                values = (full,(losses(conditional)*fail).sum(1))
                ref = stored['scores'][MODELS.index(method),k:k+len(block),t,:2]
                errors.append(np.max(np.abs(ref-np.stack(values,axis=1))))
    print('Torch primary H, index-space full and wrong Brier sums, max error',max(errors),
          'top ties',ties,'of',96*6*HOLD_N)
    assert max(errors)<1e-8


def main(mode):
    if mode=='smoke':
        refit()
        w = archive(DEV[:1],np.arange(7))[0]
        a = replay(0,w)
        dev,names = load('develop')
        old = dev[0][:,[0,names.index('swapcos')]]
        np.testing.assert_allclose(a,old,atol=2e-10)
        test = iid(0,w,REPEAT_N)
        print('development score check max abs',abs(a-old).max(),'iid',test,'CPU',process_time())
    elif mode=='choices':
        check_choices()
    elif mode=='audit':
        refit()
        z = np.load(CACHE/'outcomes.npz')
        use = np.arange(0,96,8)
        ws = archive(TEST[use],np.arange(7))
        independent = np.stack([replay(i,block) for i,block in zip(TEST[use],ws)])
        ref = z['obs'][use][:,:,[0,z['names'].tolist().index('swapcos')]]
        error = np.abs(independent-ref).max((0,1))
        print('original panels replay',len(use)*7,'independent logits, G and cosine errors',error)
        np.testing.assert_allclose(independent,ref,atol=2e-10)
    else:
        section = int(mode)
        block = TEST[section*32:(section+1)*32]
        ws = archive(block,np.arange(len(STEPS)))
        scores = []
        for i,w in zip(block,ws):
            scores.append(iid(i,w,REPEAT_N))
            if len(scores)%8==0:
                print('iid last index',i,'CPU',round(process_time(),2))
        np.savez(CACHE/f'iid-{section}.npz',ids=block,values=np.stack(scores))


if __name__=='__main__':
    main(sys.argv[1])
