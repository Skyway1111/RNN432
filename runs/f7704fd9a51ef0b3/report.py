"""An audit from the committed per-initialization score arrays."""
import numpy as np
from paths import CUTS, ROOT
from primary import bootstrap, inference


def table(label, rows, fmt=".5f"):
    print("\n"+label)
    for tag, values in rows:
        print(f"{tag:20}", " ".join(format(x,fmt) for x in np.ravel(values)))


def ratios(draws, rows):
    a = np.column_stack([x for _, x, _ in rows])
    b = np.column_stack([y if y is not None else np.ones_like(x) for _,x,y in rows])
    mu = a.sum(0)/b.sum(0)
    lo, hi = np.quantile((draws @ a)/(draws @ b), [.025,.975], axis=0)
    for (label, _, _), base, l, h in zip(rows, mu, lo, hi):
        print(f"{label:46} {base:.7f} [{l:.7f},{h:.7f}]")


def weights(m, draws):
    print("\nW = absolute weights, inc = movement since previous listed age (first from W0).")
    print("SSE over weights and starts, normalized by freezing W0 or predicting zero inc,m,v.")
    print("floor is half the expected squared sibling difference. raw=ending r, scalar=s, richer=x.")
    tags = ("floor","mean","init","Qr","Cr","Fr","Ur","Qs","Cs","Fs","Us","Q","C","F","U","Ux","UF","UQ")
    z = m["sse-zero"].sum(0)
    for i, name in enumerate(("W","increment","Adam first moment","Adam second moment")):
        table(name, ((k,m["sse-"+k].sum(0)[:,i]/z[:,i]) for k in tags))
    table("Absolute RMSE per weight for U", ((key, np.sqrt(m["sse-U"][:,:,i].mean(0)/432))
                                          for i,key in enumerate(("W","increment","m","v"))), ".7g")
    table("Raw predicted W and increment direction statistics by age", (
        (f"{k} {kind}", m[kind+"-"+k][:,:,d].mean(0))
        for d in range(2) for kind in ("sign","cos") for k in ("Ur","Qr","Cr","U","sibling")))
    print("First 10 rows are cumulative, second 10 increment since preceding age.")
    for j in (2,5):
        table(f"Block audit {CUTS[j]} W ratio, inc ratio, respective noise floors", (
            (key, [*(m["sse-"+key+"-U"].sum(0)[j,:2]/m["sse-"+key+"-zero"].sum(0)[j,:2]),
                   *(m["sse-"+key+"-floor"].sum(0)[j,:2]/m["sse-"+key+"-zero"].sum(0)[j,:2])]) for key in "aRO"))
    table("Uncertainty in W and inc per block at 32768. Entries are paired mean raw SSE", (
        (k+" "+tag, m[f"sse-{k}-{tag}"][:,-1,:2].mean(0)) for k in "aRO" for tag in ("zero","U","floor")))
    table("Additional controls", [
        ("U mean differences",m["inc-difference"].sum(0)/z[:,1]),
        ("U wrong-start W",m["sse-wrong-start"][:,:,0].sum(0)/z[:,0]),
        ("U transfer W,inc",m["sse-transfer"].sum(0)/z[-1,:2]),
        ("U W/||Wtrue||²",m["sse-U"][:,:,0].sum(0)/m["abs-weight-target"].sum(0))])
    print("Pointwise intervals, small forecasts. Second-moment adjustment K, rate-only L, iid Qr, balanced Ur.")
    rows = []
    for j in (0,2):
        for tag in ("Ur","Qr","K","L"):
            rows.append((f"{CUTS[j]} {tag} W/freeze",m["sse-"+tag][:,j,0],m["sse-zero"][:,j,0]))
        for tag in ("Qr","L","Ur"):
            rows.append((f"{CUTS[j]} K minus {tag} W /freeze",m["sse-K"][:,j,0]-m["sse-"+tag][:,j,0],m["sse-zero"][:,j,0]))
            rows.append((f"{CUTS[j]} K minus {tag} choice",m["same-K"][:,j]-m["same-"+tag.rstrip("r")][:,j],None))
    ratios(draws, rows)
    table("First three ages. Raw relative v SSE, relative W movement norm, exact choice", (
        (k, np.r_[m["sse-"+k][:,:,3].sum(0)[:3]/z[:3,3],
                  np.sqrt(m["energy-"+k][:,:,0].sum(0)[:3]/z[:3,0]), m["same-"+k.rstrip("r")].mean(0)[:3]])
        for k in ("Ur","Fr","Cr","Qr","K","L")))


def behavior(m, draws):
    for key, methods in (("same",["solver","mispaired","Q","F","C","U","sibling","modal-prior","modal-Q","modal-U"]),
                         ("wrong",["mispaired","Q","F","C","U","sibling","modal-prior","modal-Q","modal-U"]),
                         ("role",["input","Q","F","C","U","sibling"]),
                         ("brier",["solver","prior","Q","F","C","U","floor"]),
                         ("errbrier",["prior","Q","F","C","U","floor"]),
                         ("oraclewrong",["prior","Q","U"]),
                         ("whichwrong",["prior","Q","U"]),
                         ("flag",["prior","Q","U"])):
        table(key, ((k,m[key+"-"+k].mean(0)) for k in methods))
    print("same = exact choice. wrong = same wrong choice given target error, averaged within start.")
    print("oraclewrong and whichwrong = conditional mode agreement and Brier given a known error.")
    print("flag = target error rate among 819/8192 queries with highest predicted error probability.")
    table("Panel checks", ((k,m[k].mean(0)) for k in ("same-panel0","same-panel1","wrong-panel0","wrong-panel1")))
    table("Pooled wrong-choice agreement", [("U",m["wrongmass-U"].sum(0)/m["errrate"].sum(0))])
    for j,label in enumerate(("accuracy","G")):
        table("Means "+label, ((k,m["ag-"+k][:,:,j].mean(0)) for k in ("target","prior","Q","C","F","U","Ucal")))
        table("MAE "+label, ((k,m["ag-mae-"+k][:,:,j].mean(0)) for k in ("prior","median","Qcal","Ccal","Fcal","U","Ucal")))
    ab = m["clock-ab"]
    print("\nRestricted time to sustained .75, 512-step check interval, cap 32256.")
    print("siblings n, censored, mean, medians", len(ab),(ab==32256).sum(0),ab.mean(0),np.median(ab,0))
    table("Forecast mean, MAE, RMSE", ((k,[m["clock-"+k].mean(),m["clock-mae-"+k].mean(),np.sqrt(m["clock-mse-"+k].mean())])
            for k in ("prior","median","Q","Qcal","C","Ccal","F","Fcal","U","Ucal")), ".2f")
    print("Pointwise intervals, clocks, behavior and increments. Positive baseline minus U favors U.")
    rows = []
    for k in ("prior","median","Qcal"):
        rows.append((k+" minus Ucal clock MAE",m["clock-mae-"+k]-m["clock-mae-Ucal"],None))
    for j in (2,5):
        a = str(CUTS[j])
        rows.extend([(a+" prior minus U Brier",(m["brier-prior"]-m["brier-U"])[:,j],None),
                     (a+" error Brier gain",(m["errbrier-prior"]-m["errbrier-U"])[:,j],None),
                     (a+" U wrong vs wrong start",(m["wrong-U"]-m["wrong-mispaired"])[:,j],None),
                     (a+" U inc sign",m["sign-Ur"][:,j,1],None),
                     (a+" U minus scalar W/freeze",m["sse-U"][:,j,0]-m["sse-Us"][:,j,0],m["sse-zero"][:,j,0]),
                     (a+" U vs UF W/freeze",m["sse-U"][:,j,0]-m["sse-UF"][:,j,0],m["sse-zero"][:,j,0])])
        for l, name in enumerate(("accuracy","G")):
            rows.append((a+" prior minus Ucal "+name+" MAE", (m["ag-mae-prior"]-m["ag-mae-Ucal"])[:,j,l], None))
    ratios(draws, rows)


def diagnostic(m, d, draws):
    print("\nExploratory squared loss. H noise, V distinct-start variation, S=V−H conditional-mean signal.")
    print("Other columns R risk, B squared common bias (cross-start residual), I=V−R+B identity gain.")
    print("Mean differences of Y across siblings isolate H. Negative S or B estimates are possible.")
    print("W denotes displacement from W0, so its unconditional baseline moves each W0 by a shared vector.")
    rows = []
    for key in ("W","inc","m","v","choice","mistake","role","A","G"):
        a = d[key]
        table(key+" H V S R B I", ((str(t),u) for t,u in zip(CUTS,a.mean(0))),".7g")
        if key in ("W","inc","choice","mistake","role"):
            for j in (2,5):
                g = a[:,j]
                name = key+" "+str(CUTS[j])
                rows += [(name+" S",g[:,2],None),(name+" V−R",g[:,1]-g[:,3],None),(name+" I",g[:,5],None)]
    table("Clock and large-edge event H V S R B I", [(k,d[k].mean(0)) for k in ("clock","spike")],".7g")
    print("Pointwise paired intervals using delete-one pseudovalues for cross-start products.")
    ratios(draws,rows)
    table("Applying predicted mean W directly. Accuracy, same, wrong", [(str(CUTS[j]),d[f"mean-model-{j}"].mean(0)) for j in (2,5)])
    print("Most negative edge. U hit, sibling hit, U source hit, sibling source hit, sibling receiver hit", d["edge"].mean(0))
    print("Has R < −3. Rates A,B,U and sibling joint counts",d["spike-indicator"].mean(0),
          np.bincount(d["spike-indicator"][:,:2].sum(1).astype(int),minlength=3))
    c = d["concentration"].sum(0)
    print("R < −3 fraction of edges and R energy",c[0]/(256*len(m["same-U"])),c[1]/c[2])
    for tag in ("W","inc"):
        table("R "+tag+" fractions of edges, U SSE, floor and movement", ((k,d[f"{tag}-{k}"].sum(0)/d[f"{tag}-all"].sum(0))
            for k in ("severe","column")))
    print("Severe is a truth-selected diagnostic union across A,B,U. Column uses largest input in U alone.")


def extra(draws):
    s = np.load(ROOT/"specific.npz")
    table("Top 82 exact wrong predictions per model, mean predicted and observed at 4096 then 32768", (
        (k,np.stack([s["p-"+k].mean(0),s["hit-"+k].mean(0)],1)) for k in ("prior","Q","U")))
    ratios(draws,[(f"{t} U minus prior specific wrong rate",(s["hit-U"]-s["hit-prior"])[:,j],None) for j,t in enumerate((4096,32768))])
    print("Start 5570000. Most likely specific error by age, zero-based panel row, label, guess, probability, choices A and B")
    print(s["examples"])
    print("Inputs",s["input"])
    u = np.load(ROOT/"uncertainty.npz")
    for j,name in enumerate(("W", "increment")):
        table("Mean log variance + error²/variance, "+name, ((k,u["score-"+k][:,:,j].mean(0))
              for k in ("geometry","mag","source","both")))
        table("RMS calibration, "+name, ((k,u[k+"-both"][:,:,j].mean(0)) for k in ("cover","std2")))
    print("cover: fraction within 1.96 assigned RMS. std2: mean squared standardized error. No normality assumed.")
    ratios(draws,[(f"{CUTS[t]} {key} minus both log variance score",(u["score-"+key]-u["score-both"])[:,t,0],None)
                  for t in (2,5) for key in ("geometry","source","mag")])
    alt = np.load(ROOT/"alternatives.npz")
    for j in (0,2,5):
        tags = ["U","Q","runner","redraw"] if j==5 else ["U","Q","runner","redraw","sobol","pair-iid"]
        table(f"Additional raw controls {CUTS[j]} n={len(alt[f'U-{j}'])} W SSE, choice, mistake, recent sign (early only)",
              ((k,alt[f"{k}-{j}"].mean(0)) for k in tags))
        rows = []
        for k in tags[1:]:
            a,b = alt[f"U-{j}"],alt[f"{k}-{j}"]
            rows += [(str(CUTS[j])+" U minus "+k+" choice",a[:,1]-b[:,1],None),
                     (str(CUTS[j])+" U/"+k+" W SSE",a[:,0],b[:,0])]
        ratios(draws if j!=5 else bootstrap(16),rows)
    g = np.load(ROOT/"gauge.npz")["rows"]
    table("Relabel then restore hidden units, same U samples, first 12 starts",[
        ("W SSE / motion", g[:,:,0].sum(0)/g[:,:,1].sum(0)),
        ("choice disagreement",g[:,:,2].mean(0))])


def followup(m, draws):
    a = np.load(ROOT/"reliability.npz")["rows"]
    table("Posthoc identity dispersion D, covariance C, I, half I, marginal/half/original Brier", (
        (str(t), row) for t,row in zip(CUTS, a.mean(0))),".7f")
    print("Marginal replaces the learner-specific forecast by the average of 103 other virtual forecasts.")
    print("Half mixes that marginal with the original in equal parts. Identity gain at scale a is 2aC−a²D.")
    rows = []
    for j in (2,5):
        b = a[:,j]
        rows.extend([(f"{CUTS[j]} fitted slope C/D",b[:,1],b[:,0]),
                     (f"{CUTS[j]} identity gain at scale 1/2",b[:,3],None),
                     (f"{CUTS[j]} marginal minus original Brier",b[:,4]-b[:,6],None),
                     (f"{CUTS[j]} original minus half Brier",b[:,6]-b[:,5],None)])
    ratios(draws, rows)
    c = dict(np.load(ROOT/"crossover.npz"))
    n = len(c["KQ"])
    z = m["sse-zero"][:n,2,0]
    for key, tag in (("QQ","Qr"),("KK","K")):
        c[key] = np.column_stack([m["sse-"+tag][:n,2,0],m["same-"+tag.rstrip("r")][:n,2]])
    table(f"Posthoc optimizer crossover at 1024, first {n} at 4096. Relative W SSE and exact choice", (
        (k, [v[:,0].sum()/z.sum(),v[:,1].mean()]) for k,v in c.items()))
    rows = []
    for p,q in (("KQ","QQ"),("QK","QQ"),("KK","KQ"),("KK","QK")):
        rows += [(p+" minus "+q+" W /freeze",c[p][:,0]-c[q][:,0],z),
                 (p+" minus "+q+" choice",c[p][:,1]-c[q][:,1],None)]
    ratios(bootstrap(n), rows)


def sensitivity(m, d, draws):
    print("\nPointwise sensitivity checks, paired start-level intervals")
    rows = []
    for j in (2,5):
        for k in ("W","inc"):
            i = int(k=="inc")
            ref = m["sse-zero"][:,j,i]
            tag = f"{CUTS[j]} {k} "
            rows += [(tag+"noise/freeze",m["sse-floor"][:,j,i],ref),
                     (tag+"U/C",m["sse-U"][:,j,i],m["sse-C"][:,j,i]),
                     (tag+"U/F",m["sse-U"][:,j,i],m["sse-F"][:,j,i])]
        rows.append((f"{CUTS[j]} U identity gain / signal, W", d["W"][:,j,5],d["W"][:,j,2]))
        rows.append((f"{CUTS[j]} U identity gain / signal, choice",d["choice"][:,j,5],d["choice"][:,j,2]))
    for k in ("W","inc"):
        rows += [(k+" SSE in severe R union / R",d[k+"-severe"][:,1],d[k+"-all"][:,1]),
                 (k+" SSE in forecast a column / R",d[k+"-column"][:,1],d[k+"-all"][:,1])]
    rows += [("R energy on R < -3",d["concentration"][:,1],d["concentration"][:,2]),
             ("U late most negative edge accuracy",d["edge"][:,0],None),
             ("sibling most negative edge agreement",d["edge"][:,1],None)]
    ratios(draws, rows)


if __name__ == "__main__":
    with np.load(ROOT/"metrics.npz") as z:
        m = dict(z)
    print("Ages", CUTS)
    draws = bootstrap(len(m["same-U"]))
    inference(m,draws)
    weights(m,draws)
    behavior(m,draws)
    diagnostic(m,np.load(ROOT/"detail.npz"),draws)
    extra(draws)
    followup(m,draws)
    sensitivity(m,np.load(ROOT/"detail.npz"),draws)
