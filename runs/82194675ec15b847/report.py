"""Paired contrasts. Recompute results from the per-start arrays."""
import hashlib

import numpy as np

import audit
import conditional
import decisions


def decode(array, fields):
    assert array.shape[-1] == len(fields.split())
    return dict(zip(fields.split(), np.moveaxis(array, -1, 0)))


def change(a):
    return a[:, 1]-a[:, 0]


class Summary:
    def __init__(self, n, seed):
        rng = np.random.default_rng(seed)
        self.weights = rng.multinomial(n, np.full(n, 1/n), size=20000).astype(float)/n

    def show(self, title, values, den=None):
        x = np.column_stack(list(values.values()))
        assert x.shape[1] == len(values) and np.isfinite(x).all()
        point = x.mean(0)
        samples = self.weights @ x
        if den is not None:
            d = self.weights @ den
            assert (d > 0).all()
            samples /= d[:, None]
            point /= den.mean()
        bands = np.quantile(samples, [.025, .975], axis=0)
        print(title)
        for key, p, lo, hi in zip(values, point, *bands):
            print(f"  {key:22s} {p: .6f} [{lo: .6f},{hi: .6f}]")


def snapshots(title, data):
    print(title, "16384   1048576    change")
    for key, value in data.items():
        early, late = value.mean(0)
        print(f"  {key:22s} {early: .6f}  {late: .6f}  {late-early: .6f}")


def load(name):
    path = audit.HERE/(name+".npz")
    print(path.name, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    with np.load(path) as f:
        return dict(f)


def counts(ids, v, a):
    passed = (v > .5*a) & (a > 0)
    print(f"  {passed.sum()}/{len(v)} above half, {sum(a <= 0)} nonpositive accuracy gains")
    for i in np.where(~passed)[0]:
        print(f"  {ids[i]}: V gain {v[i]:.6f} vs accuracy gain {a[i]:.6f}")
    return passed


def observed(group, main, repeat, table):
    ids = main["ids"]
    d = decode(main["direct"], audit.DIRECT)
    t = decode(main["twin"], audit.TWIN)
    r = decode(main["ref"], audit.REFERENCES)
    acc = change(d["accuracy"])
    snapshots("Ordinary", {k: v for k, v in d.items() if k != "ties"})
    print("Control means", " ".join(f"{k}={v.mean():.6f}" for k, v in r.items()))
    print("Fractional rank choice (descending) at both checkpoints")
    print(main["ranks"].mean(0).round(6))
    rank = conditional.expected_rank()
    rank_v = main["ranks"] @ rank.sum(0)
    rank_late = main["ranks"] @ rank[-2:].sum(0)
    print("NumPy maximum tie counts, direct / twin appearances / conditional",
          int(d["ties"].sum()), int(t["ties"].sum()), int(main["cond"][..., -1].sum()))
    v = change(d["total"])
    a_pass = counts(ids, v, acc)
    table.show("Ordinary gains and start prevalence", dict(accuracy=acc, V=v,
               last_two=change(d["late"]), above_half=a_pass))
    delta = {k: change(d[k]) for k in ("total", "late", "last", "rank", "rank_late", "fix8_late", "fix9_last")}
    delta.update(exact_rank=change(rank_v), exact_rank_late=change(rank_late),
                 excess_vs_rank=v-change(d["rank"]), rank_MC_gap=change(d["rank"]-rank_v))
    table.show("Shares of ordinary accuracy gain", delta, acc)
    cap = {}
    for key, row in (("total", rank.sum(0)), ("late", rank[-2:].sum(0)), ("last", rank[-1])):
        errors = np.delete(row, 1)
        limit = acc*row[1]+(1-d["accuracy"][:, 1])*errors.max()-(1-d["accuracy"][:, 0])*errors.min()
        cap[key+"_max"] = limit
        cap[key+"_excess"] = change(d[key])-limit
    table.show("Sharp rank-only upper limits at the two measured accuracies and observed excess", cap, acc)
    _, lo, hi, _ = conditional.fixed_order()
    table.show("Last projection vs one-fixed-old-winner bound, raw levels",
               dict(warm=d["last"][:, 0], end=d["last"][:, 1], end_excess=d["last"][:, 1]-float(hi),
                    gain=change(d["last"]), gain_less_example=change(d["last"])-float(hi-lo)))
    table.show("Per arrival V shares", {str(k+1): change(main["steps"][:, :, k-2]) for k in audit.RANGE}, acc)

    for j, name in enumerate(("one arrival", "full suffix")):
        z = {k: val[:, :, j].sum(2) for k, val in t.items() if k in "V X G C reverse other C4".split()}
        snapshots("Twin "+name, z)
        shares = {k: change(val) for k, val in z.items()}
        shares.update(V_minus_direct=shares["V"]-v)
        for key in ("X", "C", "C4"):
            shares[key+"_last_two"] = change(t[key][:, :, j, -2:].sum(2))
        table.show("Twin "+name+" shares", shares, acc)
        table.show("Start share above half of accuracy gain",
                   {k: (shares[k] > .5*acc) & (acc > 0) for k in ("X", "C", "C4")})
        print("By arrival, mean X C C4 gains, raw P(switch), P(correct pair), P(four) before and after")
        for k in audit.RANGE:
            y = [change(t[key][:, :, j, k-2]).mean() for key in ("X", "C", "C4")]
            rates = [t[key][:, :, j, k-2].mean(0) for key in ("switch", "both", "four")]
            print(" ", k+1, np.r_[y, np.array(rates).ravel()].round(6))
    table.show("Effect of redrawing only one vs the entire suffix, shares",
               {k: change(t[k][:, :, 0].sum(2)-t[k][:, :, 1].sum(2)) for k in ("X", "C", "C4")}, acc)

    rep_a, rep_terms = change(repeat["hit"]), change(repeat["steps"])
    rep_v = rep_terms.sum(1)
    print("Independent SIMD repeat")
    passed = counts(ids, rep_v, rep_a)
    print("Changed majority status", ids[passed != a_pass])
    rep = dict(V=rep_v, late=rep_terms[:, -2:].sum(1))
    for i, key in enumerate(("X", "C", "C4")):
        rep[key] = change(repeat["twin"][:, :, :, i].sum(2))
    table.show("Repeat shares", rep, rep_a)
    table.show("Repeat minus primary raw gains", {key: val-change(d[{"V":"total", "late":"late"}[key]])
               if key in ("V", "late") else val-change(t[key][:, :, 0].sum(2)) for key, val in rep.items()})

    h = decode(main["cond"], audit.COND)
    normalized = {key: val/h["mass"] for key, val in h.items() if key not in ("mass", "ties")}
    normalized["product"] = normalized["high"]*normalized["low"]
    normalized["joint_minus_product"] = normalized["joint"]-normalized["product"]
    snapshots("Conditional final H/L, weighted by 2hl and normalized within start", normalized)
    table.show("Conditional gains", {k: change(v) for k, v in normalized.items()})
    table.show("Final weighted H/L vs ordinary redraw, raw gain difference",
               dict(C=change(h["joint"]-t["C"][:, :, 0, -1]),
                    C4=change(h["quartet"]-t["C4"][:, :, 0, -1])))
    return acc, t


def strata(data, table, acc, twin):
    t = conditional.controls(data["strata"])
    print("Single-arrival conditional check, ties", data["ties"].sum())
    print("Mean signed mass", t["mass"].mean((0, 1)).round(7))
    print("Mean absolute negative mass", t["neg"].mean((0, 1)).round(7))
    v = {key: val.sum(2) for key, val in t.items()}
    snapshots("Signed conditional mass; joint rates and opposed-order pairs",
              {k: v[k] for k in ("H", "L", "C", "C_product", "C4", "C4_product", "reverse")})
    for key in ("C", "C4"):
        product = v[key+"_product"]
        lower, upper = v[key+"_min"], v[key+"_max"]
        assert np.all((v[key] > lower-1e-12) & (v[key] < upper+1e-12))
        items = dict(observed=change(v[key]), product=change(product),
                     joint_minus_product=change(v[key]-product),
                     Frechet_lower=lower[:, 1]-upper[:, 0], Frechet_upper=upper[:, 1]-lower[:, 0],
                     vs_redraw=change(v[key]-twin[key][:, :, 0].sum(2)))
        if key == "C":
            items.update(H_contribution=change(v["high_part"]), L_contribution=change(v["low_part"]))
            np.testing.assert_allclose(items["H_contribution"]+items["L_contribution"],
                                       items["product"], atol=1e-12)
        table.show("Conditional "+key+" shares", items, acc)
        table.show("Product fraction of "+key+" gain", dict(fraction=change(product)), change(v[key]))


def transitions(data, table):
    events = decode(data["events"].sum(2), decisions.LABELS)
    z = {k: v.sum(1) for k, v in events.items()}
    gain = z["end"]-z["start"]
    np.testing.assert_allclose(gain, z["fix"]-z["break"], atol=1e-14)
    print("Ordinary disjoint decision test, exact ties", data["ties"].sum())
    print("Latest top-3 branch  mass    start   end    fixes    breaks    net  both   four   stuck")
    for i, label in enumerate("HML"):
        row = {k: v[:, i].mean() for k, v in events.items()}
        print(" ", label, np.round([row[k] for k in ("mass", "start", "end", "fix", "break")]+
                                  [row["end"]-row["start"], row["both"], row["four"], row["stuck"]], 6))
    by = events["end"]-events["start"]
    table.show("Unweighted ordinary changes", dict(accuracy=gain, fixes=z["fix"], breaks=z["break"],
               both=z["both"], four=z["four"], stuck=z["stuck"], stuck_four=z["stuck_four"]))
    pieces = {k: z[k] for k in ("both", "four", "other_pre", "stuck", "stuck_four", "rival",
                               "pair_product", "pair_lo", "pair_hi")}
    pieces.update(H=by[:, 0], M=by[:, 1], L=by[:, 2], H_L_without_peer=by[:, 0]+by[:, 2]-z["both"],
                  both_minus_product=z["both"]-z["pair_product"],
                  joint_growth=z["end_both"]-z["start_both"], four_growth=z["end_four"]-z["start_four"])
    table.show("Fraction of actual net improvements, H+M+L and both+M+H_L_without_peer each sum to one",
               pieces, gain)
    table.show("Above half of per-start accuracy gain", {k: (z[k] > gain/2) & (gain > 0)
                                                       for k in ("both", "four", "stuck")})


def signs(data, main):
    n, peak = data["n"], data["peak"]
    direct = change(main["direct"])
    original = direct[:, 2] > direct[:, 0]/2
    print("Fixed-archive sign checks, fresh iid rows total / maximum per start", n.sum(), n.max())
    for count in (640, 960):
        pos, neg, gain = (peak >= np.log(count/.05)).T
        print("  log threshold", round(np.log(count/.05), 6), "above / below / accuracy gain",
              pos.sum(), neg.sum(), gain.sum(), "both signs", (pos & neg).sum(),
              "unresolved", (~(pos | neg)).sum(), "changed vs main", (pos != original).sum())
    print("  least peak log evidence for selected direction / positive accuracy gain",
          peak[:, :2].max(1).min().round(6), peak[:, 2].min().round(6))
    for i in np.where(~pos | neg | ~gain)[0]:
        print(" ", data["ids"][i], "draws", n[i], "peak log (+,−,gain)", peak[i].round(6))


def switch_counts(data, main, repeat):
    pos, neg = (data["peak"][:, :2] >= np.log(640/.05)).T
    assert not (pos & neg).any()
    observed = change(main["twin"][:, :, 0, :, 1].sum(2)) > change(main["direct"][:, :, 0])/2
    rerun = change(repeat["twin"][:, :, :, 0].sum(2)) > change(repeat["hit"])/2
    print("X above half, main / repeat / differing starts", observed.sum(), rerun.sum(), (observed != rerun).sum())
    print("Fixed-archive X sign checks, fresh rows total / maximum per start", data["n"].sum(), data["n"].max())
    print("  simultaneous X count range", pos.sum(), len(pos)-neg.sum(), "unresolved", data["ids"][~(pos | neg)])
    print("  resolved differing from main", data["ids"][(pos | neg) & (pos != observed)])


def origins(t, main, acc, table):
    x = t["cells"]
    reference = main["twin"][:, :, 0][:, :, :, [0, 1, 3]]
    np.testing.assert_allclose(x[:, :, 1:].sum((-1, -2)).reshape(len(x), 8, 3, 2),
                               reference.transpose(0, 2, 3, 1), atol=2e-13, rtol=0)
    values = x.sum(1)
    print("Rows warm, columns end. Same max, same second, neither, one, opposite")
    for j, key in enumerate(("V", "X", "C")):
        gain = values[:, 2*j+2]-values[:, 2*j+1]
        print(key, "mean signed change by transition")
        print(gain.mean(0).round(7))
        if j == 0:
            continue
        to_from = gain[:, :4, 4]+gain[:, 4, :4]
        same = to_from[:, :2].sum(1)
        overall = gain.sum((1, 2))
        np.testing.assert_allclose(to_from.sum(1)+gain[:, 4, 4], overall, atol=2e-13)
        table.show(key+" by changes to/from opposite responses, shares of total accuracy gain",
                   dict(same=same, from_max=to_from[:, 0], from_second=to_from[:, 1],
                        neither=to_from[:, 2], one=to_from[:, 3], opposite=gain[:, 4, 4],
                        total=overall), acc)
        table.show("Same-to-opposite share of "+key+" gain", dict(same=same), overall)


def sensitivity(s, w, table):
    table.show("Token selection sensitivity, independent SIMD. Signed shares of actual net fixes",
               {k: v for k, v in s.items() if k not in ("ids", "gain")}, s["gain"])
    table.show("Any-position-and-value witnesses, independent SIMD. Shares of actual net fixes",
               {k: v for k, v in w.items() if k not in ("ids", "gain")}, w["gain"])


def report():
    np.set_printoptions(linewidth=140, suppress=True)
    rank = conditional.expected_rank()
    print("Weights by global rank r=1..10 if rank sampled independently of the input")
    print("V    ", rank.sum(0).round(8))
    print("late ", rank[-2:].sum(0).round(8))
    print("Perfect V by arrival", rank[:, 1].round(8), "sum", round(rank[:, 1].sum(), 8))
    print("Perfect C by arrival", conditional.perfect().round(8), "sum", round(conditional.perfect().sum(), 8))
    hit, lo, hi, error = conditional.fixed_order()
    print("Sharp fixed-ranking last value bound and constant-accuracy example")
    print(f"Accuracy {hit}={float(hit):.8f}. V10 {lo} to {hi}, raw {float(lo):.8f} to {float(hi):.8f}.")
    print(f"Gain {hi-lo}={float(hi-lo):.8f}. Independent branch quadrature max error {error:.3g}.")
    for i, group in enumerate("AB"):
        print("\nCohort", group)
        main, repeat, s, d = [load(stage+group) for stage in ("main", "repeat", "strata", "decisions")]
        r, w = load("sensitivity"+group), load("witness"+group)
        t = load("transitions"+group)
        tests = load("directions"+group)
        switches = load("switches"+group)
        for data in (repeat, s, d, r, w, t, tests, switches):
            np.testing.assert_array_equal(main["ids"], data["ids"])
        summary = Summary(len(main["ids"]), 5129000+i)
        acc, twin = observed(group, main, repeat, summary)
        signs(tests, main)
        switch_counts(switches, main, repeat)
        strata(s, summary, acc, twin)
        transitions(d, summary)
        sensitivity(r, w, summary)
        origins(t, main, acc, summary)


if __name__ == "__main__":
    report()
