"""Cross the signs of the natural weight and second-moment asymmetries, independently."""
import sys
import numpy as np
from scipy.special import expit

from az import overlap as o, centers as c
from records import DEV, save, load, stats
from scores import Boot, fscore, fmt
from train import initial, train, NATIVE
from predict import forecast
from edits import cross, shift, reference, bias

T = np.array([2048,2304,2560,2816,3072,3584,4096,8192])
H = np.array([1024,4096])
N = 96


def prefix():
    seed = np.arange(2380080,2380096) if DEV else np.arange(2386600,2386600+N)
    p, _ = train(seed, initial(seed)[:,None], 0, T, [NATIVE], 12)
    save("pair_prefix", seed=seed, state=p[:,0], t=T)


def flips(s,t):
    z, f, x, y, S = stats(s[:,0])
    rev = s.copy()
    u = c.pack(s,t)[0]
    A,B,l,r = c.coord(u)
    u[:,:2] = u[:,[1,0]]
    rev[:,0] = c.expand(s[:,0], c.rebuild(u,B,A,l,r))
    np.testing.assert_allclose(stats(rev[:,0])[0], -z, atol=1.e-11)
    assert np.max(o.mass(s[:,0],rev[:,0])[:,3:5]) < 1.e-11
    return np.stack([s,cross(s,"V"),rev,cross(rev,"V")],1)


def make(s,t):
    z, f, x, y, S = stats(s[:,0])
    a = reference(s,t)
    probes = np.stack([shift(a,t,.2,0),shift(a,t,0,.2),bias(a,.1,.1),bias(a,.1,-.1)],1)
    u = flips(s,t)
    n = len(s)
    p, _, ok = forecast(np.concatenate([probes,u],1).reshape(-1,3,10), t, t+H, switch=t, scheme="bridge")
    p = p.reshape(n,8,len(H),10)
    g = stats(p[:,:4])[0]/.2
    v = c.pack(s,t)[2][:,:4]
    dx, dy = (.5*np.log(v[:,1::2]/v[:,::2])).T
    X = np.c_[x,y,dx+dy,dx-dy]
    signs = np.array([[1,1],[1,-1],[-1,1],[-1,-1]])
    features = X[:,None]*signs.repeat(2,axis=1)[None]
    pred = np.stack([fscore(p[:,4:]),expit(features@g),expit(features@g.mean(0)),
                     expit(features[:,:,:2]@g[:,:2]),expit(features[:,:,2:]@g[:,2:]),
                     expit(features[:,:,:2].sum(2,keepdims=True)*g[:,:2].mean(1)[:,None] +
                           features[:,:,2:3]*g[:,None,2])],1)
    return pred,g,X,ok.reshape(n,-1)


def init():
    d = load("pair_prefix")
    good = np.array([[o.eligible(x[0]) for x in row] for row in d["state"]])
    keep = good.all(1)
    return d["seed"][keep], d["state"][keep], good


def freeze():
    seed, w, good = init()
    pred, g, x, ok = [np.stack(k,1) for k in zip(*(make(w[:,j],t) for j,t in enumerate(T)))]
    save("pairp", seed=seed, valid=good, pred=pred, g=g, X=x, ok=ok, t=T, h=H)


def observe():
    seed, w, _ = init()
    np.testing.assert_array_equal(seed,load("pairp")["seed"])
    out = []
    for j,t in enumerate(T):
        path, info = train(seed, flips(w[:,j],t), t, t+H, [NATIVE]*4, 250+j)
        out.append((path[:,:,:,0], info[:,:,6]))
    W,lost = [np.stack(x,1) for x in zip(*out)]
    save("pair",seed=seed,w=W,lost=lost)


def contrast(y):
    a,b,c,d = np.moveaxis(y,-2,0)
    return .5*np.stack([a+b-c-d,a+c-b-d,a+d-b-c],-2)


def crossing(x):
    yes = x >= 0
    j = yes.argmax(1)
    a = x[np.arange(len(x)),j-1]
    b = x[np.arange(len(x)),j]
    t = T[j-1]-(T[j]-T[j-1])*a/np.where(a==b,1,b-a)
    return np.where(~yes.any(1),9216,np.where(j==0,1792,t))


def scores():
    p, d = load("pairp"), load("pair")
    np.testing.assert_array_equal(d["seed"],p["seed"])
    n = len(p["seed"])
    bt = Boot(n,2395040)
    y = fscore(d["w"])
    g = p["pred"]
    print("Handoff preselected by native trajectory", n, "eligible counts",p["valid"].sum(0),
          "nonoriented arm steps",d["lost"].sum(),"nonoriented endpoints",(~o.oriented(d["w"])).sum(),
          "forecast fallbacks", (~p["ok"]).sum())
    print("cut ages",T,"read times",H)
    v = contrast(y)
    w = contrast(g)
    for j,tag in enumerate(["W","v","interaction"]):
        print(tag,"mean absolute contrasts",fmt(abs(v[:,:,j,-1]).mean(0)))
    print("reversal counts vs stock in order v, W, W+v",((y[:,:,:1,-1]-.5)*(y[:,:,1:,-1]-.5)<0).sum(0))
    print("X, Y, V, J projected response coefficients by age")
    for t,vec in zip(T,p["g"][:,:,:,-1].mean(0)):
        print(t,fmt(vec))
    diff = abs(v[:,:,0,-1])-abs(v[:,:,1,-1])
    print("mean |W|−|v|",fmt(diff.mean(0)))
    actual = crossing(diff)
    print("per-root first sign crossing with censors, mean age, counts left / right",fmt(actual.mean()),
          sum(actual==1792),sum(actual==9216))
    print("Mean cross over roots",crossing(diff.mean(0,keepdims=True)))
    for j,label in enumerate(["full","linear","mean_linear","W","v","z+V"]):
        est = w[:,:,j,:,:]
        pred = g[:,:,j]
        ht = crossing(abs(est[:,:,0,-1])-abs(est[:,:,1,-1]))
        print(label,"accuracy, squared contrast error relative no effect, first crossover MAE",
              fmt([np.mean((pred[:,:,:,-1]-.5)*(y[:,:,:,-1]-.5)>0),
                   ((est[:,:,:2,-1]-v[:,:,:2,-1])**2).sum()/(v[:,:,:2,-1]**2).sum(),
                   abs(ht-actual).mean()]))
        print(label,"mean |W|−|v|",fmt((abs(est[:,:,0,-1])-abs(est[:,:,1,-1])).mean(0)))
    bt.report("P9 mean |v| at 2048", abs(v[:,0,1,-1]), gt=.05)
    bt.report("P9 |W|−|v| at 2048",diff[:,0],gt=-.06,lt=.08)
    bt.report("P9 change 2048 to 4096",diff[:,-2]-diff[:,0],gt=.045)
    bt.report("P9 |W|−|v| at 8192",diff[:,-1],gt=.095)
    bt.report("P9 mean crossover including censors",actual)
    for j, tag in enumerate(["full","linear","mean_linear","W","v","z+V"]):
        est = w[:,:,j,:,:]
        pred = g[:,:,j]
        ht = crossing(abs(est[:,:,0,-1])-abs(est[:,:,1,-1]))
        bt.report("P9 "+tag+" cross MAE",abs(ht-actual),lt=[160,350][j] if j<2 else None)
        bt.report("P9 "+tag+" hit",(pred[:,:,:,-1]-.5)*(y[:,:,:,-1]-.5)>0,gt=.84 if j==1 else None)
        bt.report("P9 "+tag+" contrast MSE/zero",(est[:,:,:2,-1]-v[:,:,:2,-1])**2,
                  v[:,:,:2,-1]**2,lt=[.05,.15][j] if j<2 else None)
    ctrl = np.array([np.median(actual[p["seed"]%2!=k]) for k in p["seed"]%2])
    bt.report("P9 cross MAE parity median",abs(ctrl-actual))


if __name__ == "__main__":
    for step in sys.argv[1:]:
        if not step.startswith("--"):
            globals()[step]()
