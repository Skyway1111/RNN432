"""Registered inference and descriptive controls using the saved paired scores."""
import numpy as np
from pathlib import Path
from primary import bootstrap,inference
from paths import AGES

ROOT = Path(__file__).resolve().parent
np.set_printoptions(precision=7,suppress=True,linewidth=170)
names = "UACEJK"
raw = names+"PHLV"


def describe(m,draws):
    n = len(m["IE"])
    def mean(k):
        return m[k].mean(0)
    def line(label,values):
        print(f"{label:33}"," ".join(f"{x: .7f}" for x in values))
    def interval(name,x,y=None):
        y = np.ones(n) if y is None else y
        sim = draws@x/(draws@y)
        est = x.sum()/y.sum()
        lo,hi = np.quantile(sim,[.025,.975])
        print(f"{name:40} {est: .8f} [{lo:.8f},{hi:.8f}]")
    def contrast(name,x,sel):
        a = draws@(x*sel)/(draws@sel)
        b = draws@(x*~sel)/(draws@~sel)
        lo,hi = np.quantile(a-b,[.025,.975])
        print(f"{name:40} {x[sel].mean()-x[~sel].mean(): .8f} [{lo:.8f},{hi:.8f}]")
    print("\nAll further intervals are pointwise, conditional on designs, fitted coefficients and query panels.")
    print("Ages",AGES)
    print("Raw rows average accuracy or agreement for the component paths. All tests retain both siblings.")
    for j,label in enumerate(("raw match","raw match | error","raw task accuracy")):
        print("\n"+label)
        line("sibling",mean("sibling")[:,j])
        for k in raw:
            line(k,mean("raw"+k)[:,j])
    print("\nInitialization shuffle. Mean match for the same query across all other starts, and own minus shuffled")
    for k in names:
        line(k+" shuffled",mean("raw"+k)[:,0]-mean("rawExcess"+k))
        line(k+" excess",mean("rawExcess"+k))
    for kind in ("mode","risk","errorBrier"):
        print("\n"+dict(mode="Modal forecast match to actual",risk="Multiclass Brier",errorBrier="Binary mistake Brier")[kind])
        if kind=="mode":
            line("true runner",mean("sibling")[:,2])
        if kind=="risk":
            line("true runner",2*(1-mean("sibling")[:,2]))
            line("sibling H",mean("H"))
        for k in ("base",*names):
            v = mean(kind+k)
            line(k,v[:,0] if kind=="mode" else v)
    print("\nStart-specific skill, multiclass. S is signal variance. I is gain after removing common bias.")
    line("S",mean("S"))
    for k in names:
        line(k+" I",mean("I"+k))
        line(k+" I/S",mean("I"+k)/mean("S"))
        line(k+" variance",mean("var"+k))
        line(k+" Brier gain vs common",mean("riskbase")-mean("risk"+k))
    print("\nStart-specific skill, mistake indicator")
    line("binary S",mean("errorS"))
    for k in names:
        line(k+" I",mean("errorI"+k))
    for age,j in ((4096,2),(32768,-1)):
        print("\nAge",age,"pointwise contrasts")
        interval("S choice",m["S"][:,j])
        interval("sibling match",m["sibling"][:,j,0])
        interval("sibling match | error",m["sibling"][:,j,1])
        for k in names:
            interval(k+" raw own - shuffled",m["rawExcess"+k][:,j])
            interval(k+" Brier improvement",m["riskbase"][:,j]-m["risk"+k][:,j])
            interval(k+" I",m["I"+k][:,j])
            interval(k+" fraction S",m["I"+k][:,j],m["S"][:,j])
            interval(k+" top 41 specific wrong rate",m["wrong"+k+str(age)])
        interval("common top 41 specific wrong rate",m["wrongbase"+str(age)])
        interval("E minus common specific wrong",m["wrongE"+str(age)]-m["wrongbase"+str(age)])
        print("Exact orthogonal decomposition. Frequency, label beyond frequency, pair beyond label, within ordered pair.")
        for k in ("S",*names):
            a = m[f"split{k}{age}"]
            line(k,a.mean(0))
            interval(k+" within ordered pair",a[:,-1])
    print("\nRaw correction controls through 4096")
    for k in "KPHLVJU":
        interval(k+"/E W SSE 1024",m["rawW"+k][:,0],m["rawWE"][:,0])
        interval(k+"-E match 1024",m["raw"+k][:,0,0]-m["rawE"][:,0,0])
        interval(k+"-E match 4096",m["raw"+k][:,2,0]-m["rawE"][:,2,0])
        if k!="K":
            interval(k+"-K match 4096",m["raw"+k][:,2,0]-m["rawK"][:,2,0])
    interval("J-U matching choice 4096",m["rawJ"][:,2,0]-m["rawU"][:,2,0])
    interval("J-U I 4096",m["IJ"][:,2]-m["IU"][:,2])
    interval("K-E I 4096",m["IK"][:,2]-m["IE"][:,2])
    o = dict(np.load(ROOT/"order-stats.npz"))
    print("\nExploratory order check. Permute first 1024 batches with one common permutation, leave later batches untouched.")
    for j in ("0","1"):
        print("gamma state",j,"median over 16 frozen development models, ordered and shuffled",np.median(o["gamma"+j],0))
    for k in ("E","K","shuffleE","shuffleK"):
        interval(k+" W/freeze 1024",o["sse"+k][:,0],m["W0"][:,0])
        interval(k+" norm ratio 1024",o["scale"+k])
        interval(k+" movement cosine 1024",o["angle"+k])
        interval(k+" choice match 4096",o["raw"+k][:,2])
    dd = o["sseshuffleK"]-o["sseshuffleE"]-o["sseK"]+o["sseE"]
    dc = o["rawshuffleK"]-o["rawshuffleE"]-o["rawK"]+o["rawE"]
    interval("shuffle minus ordered K-E SSE 1024",dd[:,0],m["W0"][:,0])
    interval("shuffle minus ordered K-E match 4096",dc[:,2])
    print("\nRole forecast. The receiver minimizes normalized record-increment MSE over positive input units.")
    hit = m["role1"]==m["role2"]
    line("sibling",hit.mean(0))
    line("largest input at W0",.5*sum((m["role"+t]==m["role0"][:,None]).mean(0) for t in "12"))
    for k in names:
        line(k,mean("rec"+k))
    z = m["gap"]
    for name,sel in [("4096 A=B",m["roleA"][:,2]==m["roleB"][:,2]),
                     ("32768 A=B",m["roleA"][:,-1]==m["roleB"][:,-1]),("W0 gap >= median",z>=np.median(z))]:
        print(name,"selected",sel.sum(),"of",n,"sibling hits by 32768 yes/no",
              int(hit[sel,-1].sum()),int(hit[~sel,-1].sum()))
        interval(name+" agreement given yes",hit[:,-1]&sel,sel)
        interval(name+" agreement given no",hit[:,-1]&~sel,~sel)
        contrast(name+" accuracy lift",m["sibling"][:,-1,2],sel)
        contrast(name+" extra choice skill",m["IE"][:,-1],sel)
    print("\nPredict sibling agreement as a binary event at each query")
    for tag in ("4096","32768"):
        v = m["together"+tag][:,-1]
        d,y,dy = v.mean(0)
        print(tag,"forecast-agree rate, target-agree rate, joint",v.mean(0))
        print("Unadjusted difference in conditional target-agree rates",dy/d-(y-dy)/(1-d))
        line("covariance to each target age",mean("same"+tag))
        interval("mean matched-query covariance",m["same"+tag][:,-1])
        interval("matched-query slope",m["same"+tag][:,-1],m["sameVar"+tag])
        line("covariance projections",mean("sameSplit"+tag))
        interval("within-pair covariance",m["sameSplit"+tag][:,-1])
    print("\nTransfer of the exact agreed slot. Pooled masks. Conflict uses A's answer.")
    for k,val in np.load(ROOT/"consensus.npz").items():
        mask,num,delta = val.T
        print(k,"selected fraction",mask.mean())
        interval("same start match",num,mask)
        interval("distinct start match",num-delta,mask)
        interval("same minus distinct",delta,mask)
    print("\nExploratory panel projection calibration at 32768. Prespecified separately before reading held targets.")
    h = dict(np.load(ROOT/"history-stats.npz"))
    for tag in ("E","half","history","late","soft"):
        interval(tag+" actual Brier",h["risk"+tag])
        interval(tag+" I",h["I"+tag])
        interval(tag+" I/S",h["I"+tag],m["S"][:,-1])
        interval(tag+" top choice match",h["match"+tag])
        line(tag+" projected contributions",h["parts"+tag].mean(0))
        if tag!="E":
            interval(tag+" I minus E",h["I"+tag]-h["IE"])
    interval("history−late I",h["Ihistory"]-h["Ilate"])
    interval("history−soft I",h["Ihistory"]-h["Isoft"])
    for j in (2,3,4,5):
        interval(str(AGES[j])+" A,B raw centered covariance",h["within"+str(j)])
        interval(str(AGES[j])+" raw transfer to late",h["transfer"+str(j)])
    print("\nFresh 4096-row panel. Same targets and coefficients, different queries only.")
    alt = dict(np.load(ROOT/"repanel-stats.npz"))
    interval("fresh K-E choice 4096",alt["rawK"]-alt["rawE"])
    interval("fresh K-P choice 4096",alt["rawK"]-alt["rawP"])
    interval("fresh S 32768",alt["S"])
    interval("fresh E I",alt["E"])
    interval("fresh E I/S",alt["E"],alt["S"])
    interval("fresh E-U I",alt["E"]-alt["U"])
    interval("fresh E-C I",alt["E"]-alt["C"])
    contrast("fresh detector agreement lift",alt["hit"],alt["sel"])
    interval("fresh choice agreement covariance",alt["same"])
    print("\nUncalibrated W risk relative to freezing W0, averaged coordinates for E,K,P,H,L,V")
    for k in raw:
        v = mean("rawW"+k)
        line(k,v/mean("W0")[:len(v)])
    for key in ("W","delta","clip","block0","block1","block2"):
        print("\n"+key,"every forecast has the same access to development. Relative squared error and I/S.")
        line("reference energy",mean(key+"0"))
        line("sibling H/reference",mean(key+"H")/mean(key+"0"))
        line("S/reference",mean(key+"S")/mean(key+"0"))
        for k in names if key in ("W","delta") else "UEK":
            line(k+" risk/reference",mean(key+k+"M")/mean(key+"0"))
            line(k+" I/S",mean(key+k+"I")/mean(key+"S"))
            interval(k+" late risk/reference",m[key+k+"M"][:,-1],m[key+"0"][:,-1])
            interval(k+" late I/S",m[key+k+"I"][:,-1],m[key+"S"][:,-1])
    print("\nLate recurrent tail. Outcome-defined R < -3, union uses both targets and raw prediction.")
    count,energy,total = m["negative"].T
    interval("fraction negative entries",count/256)
    interval("fraction in negative entries",energy,total)
    for k in "EUK":
        s,rare,column,entries,edge = m["tail"+k].T
        interval(k+" rare union fraction R",entries/256)
        interval(k+" R SSE in rare union",rare,s)
        interval(k+" R SSE in forecast selected column",column,s)
        interval(k+" identifies minimum edge",edge)
    print("\nPhysical networks at 32768")
    for k in ("rawmean","mean"):
        interval(k+" match",m[k][:,0])
        interval(k+" on actual errors",m[k][:,1])
        interval(k+" accuracy",m[k][:,2])
    a = .5*(m["clip1"]+m["clip2"])
    interval("clip target R changed decisions",1-a[:,0])
    interval("clip target accuracy shift",a[:,2]-m["sibling"][:,-1,2])


if __name__=="__main__":
    m = dict(np.load(ROOT/"metrics.npz"))
    draws = bootstrap(len(m["S"]))
    inference(m,draws)
    describe(m,draws)
    from transfer import report as transfer_report
    transfer_report()
