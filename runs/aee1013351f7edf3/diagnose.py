"""Post hoc check on new inputs after seeing D and P disagree and the Z score signs."""
import numpy as np
from exchange import ROOT, CUT, KEYS, ranks
from mirror import reflect
from panel import change_s, data, forward, swapped
from report import line

x = data(875109, 8192)
i = np.arange(len(x))
design = change_s(x,ranks(x)[0])
y, sign, m, t = reflect(x)
use = sign!=0
swaps = [(x,m,t,1), (swapped(x,m,t),t,m,1), (y,m,t,-1), (swapped(y,m,t),t,m,-1)]


def hard(w):
    d, full = [], []
    for u,a,b,k in swaps:
        z = forward(w,u)
        win = z.argmax(1)
        d.append(sign*k*(z[i,a]-z[i,b]))
        full.append(sign*k*((win==a).astype(float)-(win==b)))
    z = np.asarray(d)[:,use]
    hits = np.asarray(full)[:,use]
    return [np.mean(d), z.mean(), np.sign(z).mean(), hits.mean(),
            (z>0).all(0).mean(), (z<0).all(0).mean(),
            (hits>0).all(0).mean(),(hits<0).all(0).mean()]


def margins(w):
    out = []
    for u,a,b in zip(*design):
        z = forward(w,u)
        out.append(z[i,a]-z[i,b])
    lo,hi = np.split(np.array(out),2)
    return (lo+hi)/2, hi-lo


def movement(b,d):
    return (np.sign(b+d/2)-np.sign(b-d/2)).mean()/2


def decompose(e,x):
    be,de = margins(e)
    bx,dx = margins(x)
    p,q = movement(be,de),movement(bx,dx)
    mid = .5*(q-p+movement(bx,de)-movement(be,dx))
    return [(be-de/2>0).mean(),(bx-dx/2>0).mean(),q-p,mid,q-p-mid]


def patch(e,v,sel):
    g = sel[1]*sel[3]
    top,bottom = np.argsort(g)[-16:]+16,np.argsort(g)[:16]+16
    d = v-e
    dose = np.linalg.norm(d[top])
    baseline = margins(e)[1].mean()
    def test(ix):
        w = e.copy()
        w[ix] += d[ix]*dose/np.linalg.norm(d[ix])
        return margins(w)[1].mean()-baseline
    return test(top),test(bottom)


with np.load(ROOT/'weights.npz') as raw, np.load(ROOT/'patch.npz') as patches:
    ws, pair, sel = raw['weights'].astype(float), raw['hard'][:,1].astype(float), patches['selection']
print('Post hoc 875109 n=8192, discordant quartet rows',use.sum())
a,b = [np.array([hard(w) for w in pair[:,j]]) for j in (0,2)]
for j,name in enumerate(('L', 'conditional margin', 'conditional binary response', 'conditional full response',
                         'all4 Z pair', 'all4 Zp pair', 'all4 Z overall', 'all4 Zp overall')):
    for arm,values in [('Z',a),('Zp',b),('Z−Zp',a-b)]:
        line(name+' '+arm,values[:,j])
def arm(a,t=CUT):
    return ws[:,KEYS.index((a,t))]
result = np.array([decompose(*row) for row in zip(arm('E'),arm('X'))])
for k,v in zip(('low M>T E','low M>T X','P X−E','midpoint contribution','change contribution'),result.T):
    line(k,v)
effects = np.array([patch(*row) for row in zip(arm('E',CUT+16),arm('V',CUT+16),sel)])
line('V +16 top16 D',effects[:,0])
line('V +16 equal-norm bottom16 D',effects[:,1])
