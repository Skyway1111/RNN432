"""Frozen gradients. Decouple marginal gradient noise from time correlation and drift."""
import numpy as np
from scipy.signal import lfilter
from az import learner
from paths import BASE, ROOT, load, stream, stats


def gradients(w,x):
    s = np.zeros((3,432),np.float32)
    s[0] = w
    g = np.empty((len(x),432))
    for t in range(len(x)):
        s[1].fill(0)
        learner.advance(s,0,x[t:t+1])
        g[t] = s[1]*10
    np.testing.assert_array_equal(s[0],w)
    return g


def check(w,x):
    g = gradients(w,x)
    m = lfilter([.1],[1.,-.9],g,axis=0)/(1-.9**np.arange(1,len(x)+1))[:,None]
    v = g[64:].var(0)
    h = m[64:].var(0)
    return np.stack((v,h,np.square(g[64:]).mean(0),np.square(m[64:]).mean(0)))


def summarize(a):
    # Sums of variance over each layer, then medians over starts.
    for name,sl in zip(("all","a","R","O"),(slice(None),slice(16),slice(16,272),slice(272,None))):
        z = a[:,:,:,sl].sum(-1)
        full,ordinary,balanced = z.transpose(1,2,0)
        print(name,"iid128/full, Bal128/full, gamma iid, gamma Bal, Bal K noise/full, K input/full, H input/full")
        q = (.125-1/19)/(1-1/19)
        qh = (.5-1/19)/(1-1/19)
        cols = np.stack([ordinary[0]/full[0], balanced[0]/full[0],ordinary[1]/ordinary[0],
                         balanced[1]/balanced[0],(q*balanced[0]+(1-q)*balanced[1])/full[0],
                         (q*balanced[2]+(1-q)*balanced[3])/full[2],
                         (qh*balanced[2]+(1-qh)*balanced[3])/full[2]])
        print("median",np.median(cols,axis=1),"min/max K noise",cols[4].min(),cols[4].max())


if __name__=="__main__":
    grids = stream(2,512)
    values = {}
    for j,ws in enumerate((load("dev0"),load("devU")[:,0])):
        rows = []
        for i,w in enumerate(ws[:16]):
            x = np.random.default_rng(BASE+5300+16*j+i).standard_normal((512,10,1024),dtype=np.float32)
            rows.append([check(w,y) for y in (x,x[:,:,:128].copy(),grids)])
        print("frozen dev",j,"n",len(rows),stats())
        values["state"+str(j)] = np.array(rows)
        summarize(values["state"+str(j)])
    np.savez_compressed(ROOT/"noise.npz",**{k:np.stack([v[:,:,:,s].sum(-1) for s in
                         (slice(16),slice(16,272),slice(272,None))],-1) for k,v in values.items()})
