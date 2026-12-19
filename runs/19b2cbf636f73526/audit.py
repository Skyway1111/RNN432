"""Independent torch FP64 recount, direct AdamW replay, and archive cross-check."""
from functools import lru_cache
import sys

import numpy as np
import torch

import archive
import dose
import echo
import match
import reliability
import forecast
import geometry
import replay
import results
import score
import secant
import train
import velocity
import verify
from base import DEV, digest, log, pack, prefix, read, write
from replay import Native, labels
from verify import neural


@lru_cache
def dataset(seed):
    x = torch.tensor(np.concatenate([np.random.Generator(np.random.PCG64(k)).normal(size=(4096,10))
                                     for k in (seed,seed+1)]))
    n,z = labels(x)
    return x, n, z


def native(w, seed=1847000):
    return neural(torch.as_tensor(w,dtype=torch.double),dataset(seed)[0])


class Checks:
    def __init__(self):
        self.count = 0
        self.worst = 0.

    def __call__(self, a, b, tol=1e-11):
        a,b = (np.asarray(v,dtype=float) for v in (a,b))
        assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
        delta = float(abs(a-b).max())
        self.count += a.size
        self.worst = max(delta,self.worst)
        assert delta<tol, (delta, a,b)


def kl(a,b):
    return torch.nn.functional.kl_div(b.log_softmax(-1),a.log_softmax(-1),reduction="batchmean",log_target=True)


def frac(condition):
    return condition.double().mean().item()


def alpha(v):
    _, n,z = dataset(1847000)
    return (v.gather(1,n[:,None])-v.gather(1,z[:,None])).mean().item()


def each(raw, i, d, check):
    _,_,label = dataset(1847000)
    idx = raw["mask_O"][i]
    z = raw["cut_Z"][i,0]
    c = raw["cut_C"][i,0]
    a,w = z.copy(), c.copy()
    a[idx] = raw["cut_N"][i,0,idx]
    w[idx] = z[idx]
    h = raw["mask_S"][i]
    four = a.copy()
    four[h] = c[h]
    inputs = {"A":a,"C":c,"S":raw["cut_S"][i,0],"naturalS":four}
    z0,w0 = native(z),native(w)
    old = z0.argmax(1)
    b = native(a).argmax(1) != old
    for key, value in inputs.items():
        scores = native(value)
        ans = scores.argmax(1)
        check(kl(z0,scores),d.ac(key,"kl")[i])
        check(alpha(scores-z0),d.ac(key,"alpha")[i])
        check(frac(b & (old!=label) & (old==ans)),d.ac(key,"recoveredErr")[i])
        check(frac(b & (old!=label)),d.ac(key,"errors")[i])
    check(alpha(w0-z0),d.eff("W","alpha",0)[i])
    check(frac(w0.argmax(1)!=old),d.eff("W","chg",0)[i])
    check(kl(z0,w0),d.eff("W","kl",0)[i])
    check(np.linalg.norm(w.astype(float)-z)**2,d.eff("W","norm2",0)[i])
    b4 = native(raw["w4_Z"][i])
    for arm in ("W","M","V","F","lW","lM"):
        v = native(raw["w4_"+arm][i])
        check(frac(v.argmax(1)!=b4.argmax(1)),d.eff(arm,"chg",4)[i])
        check(alpha(v-b4),d.eff(arm,"alpha",4)[i])
        check(kl(b4,v),d.eff(arm,"kl",4)[i])
    w4 = native(raw["w4_W"][i])
    left,right = b4.argmax(1),w4.argmax(1)
    for name,u,v in (("pop",native(raw["f4_Z"][i]),native(raw["f4_W"][i])),("hold",z0,w0)):
        p,q = u.argmax(1),v.argmax(1)
        for k, value in (("chg",frac(left!=right)),("guess",frac(p!=q)),
                         ("both",frac((left!=right)&(p==left)&(q==right))),("alpha",alpha(v-u))):
            check(value,d.choice("W",name,k,4)[i])
    for j,t in enumerate((64,256)):
        stock, edited = (raw["late_"+key][i,j] for key in ("Z","W"))
        check(kl(native(stock),native(edited)),d.eff("W","kl",t)[i])
        check(np.linalg.norm(stock.astype(float)-edited)**2,d.eff("W","norm2",t)[i])


def direction(z,w):
    base = z.softmax(-1)
    u = w-z
    q = base*(u-torch.sum(base*u,dim=1,keepdim=True))
    return q/torch.sum(q*u)


def live(d, i, seed, check):
    trial = read("trial",seed)
    pred = read("pred",seed)
    q = direction(*(native(trial[k][0]) for k in ("Z","W")))
    for t in range(1,17):
        for j,(a,b) in enumerate((("W","Z"),("hW","hZ"))):
            u = native(trial[a][t])-native(trial[b][t])
            check(torch.sum(q*u),d.x["score_L"][i,t,j])
            if not j and t in (1,2,4,8,16):
                check(alpha(u),d.eff("W","alpha",t)[i])
                check(alpha(native(pred["pop_W"][t])-native(pred["pop_Z"][t])),
                      d.choice("W","pop","alpha",t)[i])
    for a in ("W","M"):
        v = torch.tensor(trial[a],dtype=torch.double)-torch.tensor(trial["Z"],dtype=torch.double)
        actual = v-v[:1]
        for method in ("H","diagonal"):
            forecast = torch.tensor(pred["motion_"+method][int(a=="M")])-v[:1]
            mask = actual[:,16:272]*forecast[:,16:272]
            sign = ((mask>0).double()+.5*(mask==0).double()).mean(1)
            check(sign, d.move(a,method,"sign")[i])
    graft = read("exchange",seed)
    spec = read("velocity",seed)
    k = int(spec["lag"])
    q = direction(*(native(trial[name][0],1850000) for name in ("Z","W")))
    z = native(graft["Z"][k],1850000)
    for name in velocity.NAMES:
        u = native(graft[name][k],1850000)
        check(torch.sum(q*(u-z)), d.vel(name,"L")[i])
        check(frac(u.argmax(1)!=z.argmax(1)),d.vel(name,"chg")[i])
    pred0,pred1 = (native(w,1850000).argmax(1) for w in (spec["base"],spec["base"]+spec["impulse"][0]))
    true0,true1 = (native(graft[kind][k],1850000).argmax(1) for kind in ("Z","P"))
    check(frac(pred0!=pred1),d.vc("H","guess")[i])
    check(frac((true0!=true1)&(pred0==true0)&(pred1==true1)),d.vc("H","both")[i])


def replay_exchange(seed, cut, mask, plan, out):
    stream = torch.Generator().manual_seed(int(seed)+(9000 if seed < DEV else 90))
    initial = cut["Z"].copy()
    active = cut["C"].copy()
    active[0,mask["O"]] = initial[0,mask["O"]]
    active[1:] = initial[1:]
    nets = {"Z":Native(seed, initial),"W":Native(seed,active)}
    tau = int(plan["tau"])
    for step in range(tau):
        x = torch.randn(1024,10,generator=stream)
        _,y = labels(x)
        for m in nets.values():
            m.take(x,y,4160+step)
    z = nets["Z"].pack()
    w = nets["W"].pack()
    for name in ("Q","P","G","mirror","scramble"):
        state = (w if name=="Q" else z).copy()
        if name=="G":
            state[2] = w[2]
        elif name in ("P","Q"):
            state[1] = (w if name=="P" else z)[1]
        else:
            state[1] = z[1]+(w[1].astype(float)-z[1])*(-1 if name=="mirror" else out["signs"])
        nets[name] = Native(seed,state)
    for step in range(9):
        for name,m in nets.items():
            np.testing.assert_array_equal(m.pack()[0],out[name][step])
        if step == 8:
            break
        x = torch.randn(1024,10,generator=stream)
        _,y = labels(x)
        for m in nets.values():
            m.take(x,y,4160+tau+step)
    log("exchange independent replay exact", seed, *nets)


def replay_dose(seed, cut, mask, out):
    stream = torch.Generator().manual_seed(int(seed)+(13000 if seed < DEV else 130))
    z = cut["Z"].astype(float)
    p = 1/(np.sqrt(z[2]/(1-.999**4160))+1e-8)
    y = cut["C"][0]-z[0]
    y[mask["O"]] = 0
    nets = []
    for k in (0,1,.125,0,1,.125):
        initial = z.copy()
        initial[0] += k*y
        nets.append(Native(seed,initial.astype(np.float32)))
    for t in range(16):
        x = torch.randn(1024,10,generator=stream)
        _,target = labels(x)
        for i,net in enumerate(nets):
            old = net.pack()[0].astype(float)
            net.take(x,target,4160+t)
            if i>=3:
                m = net.pack()[1].astype(float)
                rate = .01*((4160+t)/16384*.01**(2*(4160+t)/1048576))
                expected = (1-rate*.001)*old-rate*p*m
                with torch.no_grad():
                    for param,chunk in zip(net.params, torch.tensor(expected).split((16,256,160))):
                        param.copy_(chunk.reshape_as(param))
            np.testing.assert_array_equal(net.pack()[0], out[i,t+1])
    log("dose native and frozen denominator manual exact", seed)



def replay_echo(seed,cut,mask,expected):
    stream = torch.Generator().manual_seed(int(seed)+(15000 if seed < DEV else 150))
    z = cut["Z"].copy()
    delta = cut["C"].astype(float)-z
    delta[:,mask["O"]] = 0.
    b = Native(seed,z)
    ongoing = []
    for k in (1,2):
        st = z.copy()
        st[k] = z[k]+delta[k]
        ongoing.append(Native(seed,st))
    at = (0,4,16,64,256)
    delayed = []
    for j in range(260):
        if j in at:
            i = at.index(j)
            stored = [net.pack() for net in (b,*ongoing)]
            np.testing.assert_array_equal(np.stack(stored),expected["starts"][i])
            for k in (1,2):
                values = []
                inherited = stored[0].copy()
                inherited[k] = inherited[k].astype(float)+(.9 if k==1 else .999)**j*delta[k]
                values.append(inherited)
                for row in (k,0):
                    target = stored[0].copy()
                    target[row] = stored[k][row]
                    values.append(target)
                for channel, state in zip((1,3,4),values):
                    delayed.append((Native(seed,state),1+(k-1)*5+channel))
        x = torch.randn(1024,10,generator=stream)
        _,target = labels(x)
        for model in (b,*ongoing,*[m for m,k in delayed]):
            model.take(x,target,4160+j)
        if j-3 in at:
            reference = expected["ends"][i]
            for net,k in [(b,0),(ongoing[0],1),(ongoing[1],6),*delayed]:
                np.testing.assert_array_equal(net.pack()[0],reference[k])
            delayed = []
    log("delayed inherited, current and weights-only replay exact",seed)


def check_echo(d,i,seed,check):
    x = read("echo",seed)["ends"]
    _,_,label = dataset(1856000)
    for j in (0,3,4):
        z = native(x[j,0],1856000).argmax(1)
        for k in (0,1):
            u = native(x[j,1+5*k],1856000).argmax(1)
            v = native(x[j,2+5*k],1856000).argmax(1)
            check(frac(z!=u),d.x["echo_result"][i,j,k,0,0])
            check(frac(z!=v),d.x["echo_result"][i,j,k,1,0])
            check(frac((z!=u)&(u==v)&(u!=label)),d.x["echo_result"][i,j,k,1,6])

def confirm(raw,i):
    seed = int(raw["seed"][i])

    def keep(name, arr):
        if "sha_"+name in raw:
            assert digest(arr) == raw["sha_"+name][i], name
        path = archive.file(name,seed)
        if path.exists():
            assert digest(read(name,seed)) == digest(arr), name
        else:
            write(name,seed,**arr)
        return arr

    fork, masks, cut = [keep(stage,{k[len(stage)+1:]:v[i] for k,v in raw.items()
                                   if k.startswith(stage+"_")}) for stage in ("fork","mask","cut")]
    model,stream = prefix(seed)
    np.testing.assert_array_equal(pack(model),fork["fork"])
    np.testing.assert_array_equal(stream.get_state().numpy(),fork["stream"])
    log("prefix replay exact",seed)
    keep("mask",geometry.select(seed,fork["fork"]))
    replay.check_clamp(seed,fork,masks,cut)
    pred = keep("pred",forecast.design(seed,cut,masks))
    args = (cut,masks,pred)
    spec = keep("velocity",velocity.plan(*args))
    trial = keep("trial",train.run(seed,*args))
    other = keep("repeat",train.run(seed,*args,repeat=True))
    replay.check_trial(seed,masks,cut,trial)
    replay.check_trial(seed,masks,cut,other,True)
    exchange = keep("exchange",velocity.trial(seed,*args,spec))
    exchange2 = keep("exchange2",velocity.trial(seed,*args,spec,True))
    replay_exchange(seed,cut,masks,spec,exchange)
    keep("exchangeScore",velocity.scores(*args,spec,exchange,exchange2))
    dosed = keep("dose",dict(weights=dose.run(seed,cut,masks)))
    replay_dose(seed,cut,masks,dosed["weights"])
    keep("doseScore",dict(values=dose.score(dosed["weights"],pred)))
    later = keep("echo",echo.run(seed,cut,masks))
    keep("echoScore",echo.scores(later))
    replay_echo(seed,cut,masks,later)
    keep("match",dict(values=match.score(*args)))
    keep("cross",dict(values=reliability.score(trial,other)))
    keep("score",score.score(*args,trial,other))
    verify.check_local(seed)
    verify.check_contrast(seed)
    verify.check_mask(seed)
    if secant.FILE.exists() and seed < DEV:
        recalculated = secant.diagnose(seed)
        with np.load(secant.FILE) as diagnostic:
            for k,v in recalculated.items():
                np.testing.assert_allclose(diagnostic[k][i],v,rtol=1e-10,atol=1e-11)
    else:
        verify.check_response(seed)
    log("checked every stage", seed)


def bootstrap(raw, d):
    r = results.Report(d.n)
    gen = np.random.default_rng(1848000)
    ids = gen.integers(d.n,size=(20000,d.n))
    a,b = d.ac("C","recoveredErr"), d.ac("A","errors")
    fast = r.estimate(a,b,f=results.ratio)
    direct = a[ids].sum(1)/b[ids].sum(1)
    np.testing.assert_allclose(np.percentile(direct,[2.5,97.5]), fast[1:3],atol=1e-12)
    log("paired bootstrap direct recount",*fast)


def audit(mode):
    if mode == "development":
        raw = dict(seed=np.array([DEV]),**{k:np.expand_dims(v,0) for k,v in archive.compact(DEV).items()})
    else:
        raw = results.load()
        np.testing.assert_array_equal(raw["seed"],list(archive.SEEDS))
        assert all(np.isfinite(a).all() for a in raw.values() if a.dtype.kind != "U")
    d = results.Data(raw)
    log("recount", mode, "starts",d.n,"archive",digest(raw))
    confirm(raw,0)
    check = Checks()
    for i,seed in enumerate(raw["seed"]):
        each(raw, i, d, check)
        if mode!="archived" or not i:
            live(d, i, int(seed), check)
            check_echo(d,i,int(seed),check)
        if (i+1)%32 == 0:
            log("distinct score progress",i+1,check.count,check.worst)
    log("independent FP64 recount",check.count,"largest error",check.worst)
    bootstrap(raw,d)


if __name__ == "__main__":
    if sys.argv[1] == "case":
        raw = results.load()
        for seed in map(int,sys.argv[2:]):
            confirm(raw,list(archive.SEEDS).index(seed))
    else:
        assert sys.argv[1] in ("live", "development", "archived")
        audit(sys.argv[1])
