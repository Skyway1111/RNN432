"""Exploratory last-step interventions on independent matched quartets."""
import sys

import numpy as np

from cases import CAL, CUTS, O, T, TEST, base, ci, models, quartets, vector
from edits import Eval, avg, branches, energy, joint, mean, split_order
from run import cost


def pairkey(c):
    return np.minimum(c.a, c.b) * c.k + np.maximum(c.a, c.b)


def forecast(e, cal, scores):
    """Choose one unit per unordered position pair, before inspecting its test inputs."""
    keys = pairkey(cal.c)
    wo = e.m.wo
    n = e.c.k
    idx = np.arange(n*n)
    read = abs(wo[idx//n] - wo[idx%n])
    def pooled(x):
        out = np.zeros_like(read)
        np.add.at(out, keys, x * cal.w[:, None])
        return out
    cal_loss = np.stack([joint(cal.acc) - joint(cal.did(split_order(cal.order([i]))[0]))
                         for i in range(len(e.m.wi))], 1)
    per_pair = dict(pairProd=read * abs(e.m.wi), pairOut=read,
                    pairI=pooled(cal.contrib), pairRms=pooled(cal.u**2) * energy(wo.T),
                    pairLoss=pooled(cal_loss))
    test = pairkey(e.c)
    assert np.bincount(keys, minlength=n*n)[test].min() > 0
    choices = {k:np.full(len(test), scores[k].argmax()) for k in ("prod","calI","rmsP")}
    choices.update({k:v.argmax(1)[test] for k,v in per_pair.items()})
    loss = {}
    r = np.arange(len(test))
    for key, i in choices.items():
        d = e.u[r,i,None] * wo.T[i]
        loss[key] = joint(e.acc) - joint(e.did(T * d[:,None]))
    print("  chosen pure J losses", " ".join(f"{k}={mean(v,e.w):.5f}" for k,v in loss.items()))
    return loss


def matched(e, a, b):
    """Shrink two pure edits (including shams) to the same centered norm per quartet."""
    w = e.w
    size = np.stack([np.sqrt(energy(split_order(v)[1])) for v in (a, b)])
    small = size.min(0)
    vals = []
    for length, v in zip(size, (a,b)):
        dose = np.divide(small, length, out=np.zeros_like(length), where=length>0)
        scaled = v * dose[...,None]
        pa, ma, sj, sm = e.pure(scaled)
        vals.append((joint(e.acc)-joint(e.did(split_order(v)[0])), pa, ma, pa-sj, ma-sm))
    return np.column_stack([small[:,0] > 1e-10, *(x-y for x,y in zip(*vals))])


def strict(z, c):
    return ((z.argmax(-1) == c.y) & ((z == z.max(-1,keepdims=True)).sum(-1) == 1))


def group_checks(e, mask, sign, h):
    c, w = e.c, e.w
    z = e.edited(e.order(mask))
    edit = z.argmax(-1) == c.y
    pair = e.pair_ok(z)
    assert np.all(~e.acc | e.pair) and np.all(~edit | pair)
    full_loss = branches(e.acc) - branches(edit)
    pair_loss = branches(e.pair) - branches(pair)
    veto = branches(pair & ~edit) - branches(e.pair & ~e.acc)
    assert np.array_equal(full_loss, pair_loss + veto)
    print("  branch full,pair,new outsider veto differences",
          *(ci(sign * (v[:,0] - v[:,1]),w) for v in (full_loss, pair_loss, veto)))
    # On the stronger branch only, replace each order difference with its weaker value.
    b = int(sign < 0)
    strong, weak = e.v[:, b, mask], e.v[:, 1-b, mask]
    assert (strong * weak >= -1e-10).all() and (abs(strong)+1e-10 >= abs(weak)).all()
    patch = np.zeros_like(e.v)
    patch[:,b,mask] = strong - weak
    clipped = h - O * patch[:,:,None]
    assert np.all(clipped >= h.min(2,keepdims=True)-1e-10)
    assert np.all(clipped <= h.max(2,keepdims=True)+1e-10)
    post = (clipped[:,:,0] - clipped[:,:,1])/2
    assert np.max(abs(post[:,0,mask] - post[:,1,mask])) < 1e-10
    d = patch @ e.m.wo.T
    a, sham = e.did(d), e.did(c.swap(d))
    np.testing.assert_allclose(clipped @ e.m.wo.T, e.edited(d), atol=1e-10)
    pure_h = h - O * T[:, :, None] * (e.u*mask)[:,None,None]
    print("  negative activation fraction pure", f"{mean(avg((pure_h < -1e-10).any(-1)),w):.5f}",
          "in-range clamp strong branch loss/sham/gain",
          ci(branches(e.acc)[:,b]-branches(a)[:,b], w),
          ci(branches(e.acc)[:,b]-branches(sham)[:,b], w),
          ci(branches(sham)[:,b]-branches(a)[:,b], w),
          "clamp joint", ci(joint(e.acc)-joint(a),w))


def negative(e, scores):
    c, w = e.c, e.w
    for label, mask in (("cal", scores["calI"] < 0), ("pointwise", e.contrib < -1e-10)):
        v = (e.u * mask) @ e.m.wo.T
        delta = T * v[:,None]
        z = e.edited(delta)
        ok, pair = z.argmax(-1) == c.y, e.pair_ok(z)
        proj = np.zeros_like(v)
        r = np.arange(len(v))
        proj[r,c.a], proj[r,c.b] = c.pair(v)/2, -c.pair(v)/2
        projected = e.did(T * proj[:,None])
        if label == "pointwise":
            assert not (e.pair & ~pair).any() and not (e.acc & ~projected).any()
        print(f"  {label} negative I terms active", f"{mean(np.abs(c.pair(v))>1e-10,w):.5f}",
              "M pair/full/pair-projected", ci(avg(e.pair)-avg(pair),w),
              ci(avg(e.acc)-avg(ok),w), ci(avg(e.acc)-avg(projected),w),
              "full harmed/rescued", vector(mean(np.stack([avg(e.acc & ~ok),avg(ok & ~e.acc)],1),w)))


def main(smoke=False):
    for n, k in CUTS[:2]:
        seed, size = (470999, 2048) if smoke else (base(n,k)+50000, TEST)
        c = quartets(n, k, size, seed)
        cal = quartets(n, k, size if smoke else CAL, 470999 if smoke else base(n,k))
        print(f"\nExploratory n={n} k={k} seed={seed} N={size}, same calibration as primary")
        actual, by_unit, by_group = [], [], []
        for label, m in models(n):
            e, a = Eval(m,c), Eval(m,cal)
            scores = a.scores()
            i = scores["prod"].argmax()
            sg = 1 if np.sign(m.wi) @ scores["prod"]**2 > 0 else -1
            mask = m.wi*sg > 0
            print(n, label, "chosen unit/sign", i, sg)
            actual.append(forecast(e, a, scores))
            p = e.order([i])
            alt = scores["out"].argmax()
            by_unit.append(matched(e, p, e.order([alt])))
            g = matched(e, e.order(mask), e.order(~mask))
            by_group.append(g)
            print("  chosen vs other sign pure: common active, raw dJ, equal dJ,dM,dJ net sham,dM net sham",
                  vector(mean(g,c.w)), "equal dM net", ci(g[:,-1],c.w))
            pure = e.edited(split_order(p)[0])
            print("  chosen unit joint loss argmax/strict",
                  vector(mean(np.stack([joint(e.acc)-joint(pure.argmax(-1)==c.y),
                                        joint(strict(e.z,c))-joint(strict(pure,c))],1),c.w)))
            group_checks(e, mask, sg, m.forward(c.x))
            negative(e,scores)
        print("Policy loss and paired difference vs prod (equal model means)")
        for key in actual[0]:
            vals = np.mean([s[key] for s in actual],0)
            print(key, ci(vals,c.w), ci(vals-np.mean([s["prod"] for s in actual],0),c.w))
        for key, v in (("prod minus SD unit",by_unit), ("winner minus other sign",by_group)):
            print(key, "active,raw dJ,equal dJ,dM,dJ-sham,dM-sham",
                  *(ci(q,c.w) for q in np.mean(v,0).T))
        cost("stress")


if __name__ == "__main__":
    main("--smoke" in sys.argv)
