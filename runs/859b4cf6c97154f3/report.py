"""Paired bootstrap and all registered tests on saved weights and scores."""
import numpy as np

from cohort import data, digest, read_frozen
from design import COUNT, EARLY, REPEAT, TAPS, PREDICT
from model import RNG, NAMES
from score import IDX, GROUPS

TAG="N U D".split()


def change_score(truth,pred):
    old,new=truth[:,:1],truth[:,1:3]
    before,after=pred[:,:1],pred[:,1:3]
    hit=(old!=new)&(old==before)&(new==after)
    return 2*hit.sum(1), (old!=new).sum(1)+(before!=after).sum(1)


class Bootstrap:
    def __init__(self,n,salt):
        self.w=RNG(2378000+salt).multinomial(n,[1/n]*n,size=20000).astype(float)/n
        self.passlist=[]

    def test(self,name,v,above=None,below=None,den=None,absolute=False):
        v=np.asarray(v,dtype=float)
        assert v.shape==(self.w.shape[1],), (name,v.shape)
        d=np.r_[v.mean(), self.w@v]
        if den is not None:
            z=np.asarray(den,dtype=float)
            q=np.r_[z.mean(), self.w@z]
            d=np.divide(d,q,out=np.full_like(q,np.nan),where=q!=0)
        if absolute:
            d=abs(d)
        empty=np.count_nonzero(~np.isfinite(d[1:]))
        if empty and den is not None and above is None and below is None:
            print(f"{name:47} {d[0]: .6f} ({v.sum():g}/{z.sum():g}) interval undefined, {empty} empty bootstrap denominators")
            return d
        lo,hi=np.quantile(d[1:],[.025,.975])
        mark=""
        if above is not None or below is not None:
            ok=(above is None or lo>above) and (below is None or hi<below)
            self.passlist.append((name,ok))
            mark=("PASS" if ok else "MISS")+(f" > {above}" if above is not None else f" < {below}")
        print(f"{name:47} {d[0]: .6f} [{lo: .6f}, {hi: .6f}] {mark}".rstrip())
        return d

    def compare_absolute(self,name,a,b,limit):
        def boot(x):
            return np.abs(np.r_[x.mean(),self.w@x])
        z=boot(a)-boot(b)
        lo,hi=np.quantile(z[1:],[.025,.975])
        ok=lo>limit
        self.passlist.append((name,ok))
        print(f"{name:47} {z[0]: .6f} [{lo: .6f}, {hi: .6f}] {'PASS' if ok else 'MISS'} > {limit}")

    def complete(self):
        print("inside bounds",sum(int(p) for n,p in self.passlist),"/",len(self.passlist))
        for name,ok in self.passlist:
            if not ok:
                print("missed",name)


class Result:
    def __init__(self,group,out,second=False):
        self.group=group
        self.arms=GROUPS[group]
        self.out=out
        self.n=len(out["i"])
        self.second=second
        self.j=out["j"]
        self.role="any" if group=="neg" else "positive"
        self.a={NAMES[k]:i for i,k in enumerate(self.arms)}
        self.obs=out["second"] if second else out["obs"]

    def get(self,name,t=64,col="Q"):
        if t==0:
            return self.out["cut"][:,IDX[col]]
        if t==3072:
            return self.out["release"][:,self.a[name],IDX[col]]
        return self.obs[:,self.a[name],TAPS.index(t),IDX[col]]

    def gap(self,left,right,t=64,col="Q"):
        return self.get(left,t,col)-self.get(right,t,col)

    def mismatch(self,name,t=1024,col=None):
        return self.gap(name,"N",t,col or self.role)!=0

    def compare(self,boot):
        t=boot.test
        g=self.gap
        m=self.mismatch
        primary=self.group=="main" and not self.second
        negative=self.group=="neg" and not self.second
        def hi(bound):
            return bound if primary else None
        t("P1 Q U-N at 64",g("U","N"),hi(0))
        t("P1 Q D-N at 64",g("D","N"),below=hi(0))
        t("P1 Q U-D at 64",g("U","D"),hi(.005))
        t("P2 role disagreement mean U,D at 1024",.5*m("U")+.5*m("D"),hi(.06))
        t("P2 Q U-D at 1024",g("U","D",1024),hi(0))
        if self.second:
            return
        if negative:
            t("P6 negative Q U-D at 64",g("U","D"),.05)
            t("P6 negative mean R U-D at 64",g("U","D",64,"meanR"),.02)
            t("P6 negative Q GD-D at 1024",g("GD","D",1024),.08)
            t("P6 negative Q HD-D at 1024",g("HD","D",1024))
        elif primary:
            t("P6 positive mean R U-D at 64",g("U","D",64,"meanR"),below=-.02)
        if not primary and not negative:
            return
        if primary:
            t("P4 recovery of U by VU at 64",g("U","VU"),.50,den=g("U","N"))
        def error(arm):
            return sum(abs(g(arm+k,"N",1024)) for k in ("U","D"))/2
        t("P4 Q error advantage B vs A at 1024",error("A")-error("B"),hi(.005))
        if primary:
            t("P4 Q error advantage B vs S at 1024",error("S")-error("B"),.02)
        t("P5 Q FD-D at 64",g("FD","D"),hi(.02))
        if primary:
            boot.compare_absolute("P5 abs(mean Q FD-D) - abs(mean FU-U)",g("FD","D"),g("FU","U"),.01)
        def norm(a):
            return self.out["stats"][:,self.a[a],2,7]
        t("P5 mean norm D/FD at 17-64",norm("D"),hi(1.3),den=norm("FD"))
        t("P5 mean norm U/FU at 17-64",norm("U"),den=norm("FU"))
        for k,threshold in [("YD",.60),("HD",.35),("GD",None)]:
            t("P5 Q recovery "+k+" at 64",g("FD",k),hi(threshold),den=g("FD","D"))
        t("P5 Q GD-RD at 64",g("GD","RD"),below=hi(-.06))
        t("Q GU-RU at matched dose at 64",g("GU","RU"))
        for arm in ("GU","GD","HU","HD"):
            t("Q "+arm+"-N at matched dose at 64",g(arm,"N"))
        t("P5 C native-D at 64",g("N","D",64,"C"),hi(.10))
        t("P5 C FD-D at 64",g("FD","D",64,"C"),hi(.04))
        t("P5 H native-U at 64",g("N","U",64,"H"),hi(0))
        t("P5 false last on H U-N at 64",g("U","N",64,"lastH"),hi(.02))
        t("P5 roles D-U at 1024",m("D")*1.-m("U"),hi(0))
        for a in ("D","U"):
            for v in ("V","B","A","F","Y","G","H","I","Z"):
                if v+a not in self.a:
                    continue
                t(f"|Q({v+a}-{a})| at 64",abs(g(v+a,a)))
                t(f"role mismatch {v+a} vs {a} at 1024",g(v+a,a,1024,self.role)!=0)
                t(f"Q({v+a}-{a}) at 1024",g(v+a,a,1024))
            for t0 in (1024,3072):
                t(f"role {a} vs N mismatch at {t0}",m(a,t0))
                t(f"accuracy {a}-N at {t0}",g(a,"N",t0,"accuracy"))
                t(f"Q {a}-N at {t0}",g(a,"N",t0))
                t(f"signed role {a} vs N mismatch at {t0}",m(a,t0,"any"))
                t(f"good original gate {a}-N at {t0}",g(a,"N",t0,"good"))
                t(f"winning positive error {a}-N at {t0}",g(a,"N",t0,"winner_abs"))
            t(f"{a} change persists after release",m(a,3072)&m(a,1024),den=m(a,1024))
            t(f"{a} same new positive identity post-release",
              m(a,3072,"positive")&m(a,1024,"positive")&(self.get(a,3072,"positive")==self.get(a,1024,"positive")),
              den=m(a,1024,"positive"))
            t(f"{a} replacement with error below .10 at 1024",
              m(a,1024,"positive")&(self.get(a,1024,"winner_abs")<.1),den=m(a,1024,"positive"))
        valid=self.get("N",0,"abs")<.10
        for condition,site in (("<.10",valid),(">=.10",~valid)):
            print("Cut target error",condition,int(site.sum()))
            if site.any():
                for arm in TAG:
                    x=self.get(arm,1024,"abs")
                    print(arm,"target gate error",round(x[site].mean(),6),
                          "role changes vs N",int(m(arm)[site].sum()),
                          "replacements with error below .10",
                          int((m(arm,1024,"positive")&
                               (self.get(arm,1024,"winner_abs")<.1))[site].sum()))

    def predict(self,boot):
        primary=self.group=="main" and not self.second
        def hi(bound):
            return bound if primary else None
        t=boot.test
        q,p=IDX["Q"],IDX[self.role]
        f=self.out["pred"]
        truth=self.gap("U","D")
        exact=f[:,1,0,q]-f[:,2,0,q]
        direct=self.out["direct"][:,:,q]
        other=self.out["cut"]
        def signs(a):
            return (1+np.sign(a)*np.sign(truth))/2
        def mse(a):
            return (a-truth)**2
        t("P3 sign field at 64",signs(exact),hi(.75))
        t("P3 MSE field/zero at 64",mse(exact),below=hi(.85),den=truth**2)
        if primary:
            t("P3 stronger MSE field/zero at 64",mse(exact),below=.15,den=truth**2)
        val=np.linalg.norm(self.out["force"],axis=2).sum(1)*np.sign(other[:,IDX["V"]])
        baselines={"constant sign":np.ones(self.n),
                   "veto":other[:,IDX["V"]],"initial force norm":val,
                   "self":other[:,IDX["beta"]],
                   "frozen pressure":direct[:,0]-direct[:,1],
                   "binary feedback":direct[:,2]-direct[:,3]}
        if f.shape[1]>3:
            baselines["J norm field"]=f[:,3,0,q]-f[:,4,0,q]
            baselines["empirical field"]=f[:,5,0,q]-f[:,6,0,q]
            t("P3 J MSE minus field MSE at 64",mse(baselines["J norm field"])-mse(exact),hi(0))
        t("P3 field minus always positive",signs(exact)-signs(1.))
        t("P3 field minus veto sign",signs(exact)-signs(other[:,IDX["V"]]))
        for label,u in baselines.items():
            # Oracle-calibrated LOO slope through zero, descriptive only.
            denom=(u*u).sum()-u*u
            calibrate=np.divide((u*truth).sum()-u*truth,denom,out=np.zeros_like(u),where=denom!=0)
            t(label+" sign at 64",signs(u))
            t(label+" LOO MSE/zero at 64",mse(calibrate*u),den=truth**2)
            t(label+" LOO MSE minus field at 64",mse(calibrate*u)-mse(exact))
            if label in ("J norm field","empirical field","binary feedback","frozen pressure"):
                t(label+" raw MSE/zero at 64",mse(u),den=truth**2)
        t("P3 MSE field/zero at 1024",
          ((f[:,1,1,q]-f[:,2,1,q])-self.gap("U","D",1024))**2,den=self.gap("U","D",1024)**2)
        truthrole=self.obs[:,:3,-1,p]
        rivals={"field":f[:,:3,1,p]}
        if f.shape[1]>3:
            rivals["J"]=f[:,[0,3,4],1,p]
            rivals["empirical"]=f[:,[0,5,6],1,p]
        for label in [self.role,"veto","pulse","self","largest"]:
            rivals["persist "+label]=np.repeat(other[:,IDX[label],None],3,axis=1)
        rivals["rival for D"]=np.column_stack((self.j,self.j,self.out["k"]))
        for name,h in rivals.items():
            num,den=change_score(truthrole,h)
            t("P3 "+name+" change F1 at 1024",num,hi(.55) if name=="field" else None,den=den)
            t(name+" role agreement at 1024",(truthrole==h).mean(1))
        for k in range(3):
            t("role agreement field "+TAG[k]+" at 1024",truthrole[:,k]==rivals["field"][:,k])
        for method,offset in (("field",1),("J",3),("empirical",5)):
            if offset>=f.shape[1]:
                continue
            for col,k in [("H",1),("C",2)]:
                delta=self.gap(TAG[k],"N",64,col)
                guess=f[:,offset+k-1,0,IDX[col]]-f[:,0,0,IDX[col]]
                t(method+" "+col+" accuracy MSE/zero at 64",(delta-guess)**2,den=delta**2)

    def table(self):
        get=self.get
        names="Q abs excess missing beta a V meanR accuracy loss H C L lastH lastL same same_wrong good winner_abs".split()
        print("t arm P_change positive_change keep_j",*names,"raw_removed_norm")
        for time in TAPS+( (3072,) if "release" in self.out else ()):
            for name in TAG if time in (1,16,256,3072) else self.a:
                shown=[self.mismatch(name,time).mean(),self.mismatch(name,time,"positive").mean(),
                       (get(name,time,self.role)==self.j).mean()]
                shown.extend(get(name,time,n).mean() for n in names)
                shown.append(self.out["stats"][:,self.a[name],TAPS.index(time),7].mean() if time!=3072 else 0)
                print(time,name,*[f"{x:.6g}" for x in shown])
        cut=self.out["cut"]
        print("cut mean",dict(zip(names,[round(float(cut[:,IDX[k]].mean()),6) for k in names])))
        print("cut signs negative V, negative a, poor j error, no positive",
              *[(cut[:,IDX[k]]<0).sum() for k in ["V","a"]],(cut[:,IDX["abs"]]>=.1).sum(),(cut[:,0]<0).sum())
        print("per-arm input sign changes from cut, missing positive, failed")
        for arm in self.a:
            w=self.obs[:,self.a[arm]]
            print(arm,((w[:,:,IDX["a"]]*cut[:,IDX["a"],None])<0).sum(0).tolist(),
                  (w[:,:,0]<0).sum(0).tolist(),int(w[:,:,IDX["failed"]].sum()))


def paired(main,others):
    early,rep=others["early"],others["repeat"]
    t=Bootstrap(early.n,4)
    g=main.gap("U","D")[:early.n]
    t.test("age effect Q8192 minus Q4096 at 64",g-early.gap("U","D"),0)
    t.complete()
    b=Bootstrap(rep.n,5)
    n=rep.n
    for name in TAG:
        left=main.get(name,1024,"positive")[:n]
        b.test(name+" role mismatch on redraw",left!=rep.get(name,1024,"positive"))
    mismatch=main.get("N",1024,"positive")[:n]!=rep.get("N",1024,"positive")
    b.test("P5 D mismatch over N-N redraw at 1024",main.mismatch("D")[:n]*1.-mismatch,0)
    b.test("P5 D mismatch over redraw repeated suffix",rep.mismatch("D")*1.-mismatch)
    b.test("interval Q U-D repeat minus first",rep.gap("U","D")-main.gap("U","D")[:n])
    b.complete()


def show(payload):
    results={}
    for ix,(group,scores) in enumerate(payload.items()):
        run=Result(group,scores)
        print("\nGROUP",group,"n",run.n,"sha256",digest(scores))
        print("Max matched dose relative error",scores["err"].max())
        run.table()
        b=Bootstrap(run.n,ix)
        run.compare(b)
        run.predict(b)
        b.complete()
        results[group]=run
        if group in ("main","neg"):
            print("Independent measurement panel")
            other=Result(group,scores,True)
            other.compare(b)
            other.predict(b)
            for a in TAG:
                b.test("measurement mismatch "+a+" at 1024",other.get(a,1024,run.role)!=run.get(a,1024,run.role))
    print("\nPaired comparisons")
    paired(results["main"],results)


def header():
    print("Output credit 859b4cf6c97154f3 | adjacent rank labels on one final recurrent row")
    print("ARC M16,10 FP32 CPU, 1024 iid N(0,I10), AdamW. Run run.sh report for saved scores, audit for checks, all for training.")
    print("Main design in plan.txt and freeze.txt. Ledger locks #1915 #1942 #1956, supplements #1966 #1972 #1981, fresh follow-up #2011 #2012.")
    print("For final value v, the true label is the old runner below S (L), the last position between S and M (C), and the old leader above M (H).")
    print("U suppresses the label contrast between C and H. D suppresses L versus C. Only the last use of the chosen recurrent row is altered.")
    print("Every forward pass and all other gradient terms are native at the current weights. Matched lengths use raw gradients before AdamW.")
    print("Starts",2362000,2362000+COUNT-1,"prefix 2364000+i through 8192, suffix 2366000+i, ordinary release 2370500+i.")
    print("Early",EARLY,"at 4096 suffix 2370100+i. Repeat",REPEAT,"at 8192 suffix 2371000+i. Independent PCG64 roots.")
    print("1,16,64,256,1024 after fork, then release to +3072. Negative E chosen entirely from 8192. No outcome selection.")
    print("Selection, pressure, forecast, measurement, second measurement PCG64 (2372000+offset,i,age), offsets 0,100,200,1000,1100.")
    print("All 2048 float64 rows except forecast B256 FP32. Predictor arms",[NAMES[k] for k in PREDICT])
    print("Intervals pair across initializations, percentile 95%, 20000 resamples PCG64 2378000..5. Pointwise only.")
    print("Unmarked lines descriptive. Role means positive increment fit except group neg, where it is all-sign threshold fit.")
    print("Q is signed threshold CDF error. excess and missing are false records and missed records, integrated conditional on prefix.")
    print("good requires positive input and mean absolute CDF error under .10. A change of best unit need not yield a good unit. Empty denominators give no interval.")
    print("For old runner S, old leader M and gate T let q,h,u be Gaussian survival probabilities at S,M,T.")
    print("Upper expected descent equals sign(input) times O_leader minus O_last times h9 times min(h*(q-u)+,(q-h)*u)/q.")
    print("Lower replaces the readout by O_last minus O_runner and the factor by min((1-q)*(u-h)+,(q-h)*(1-u))/(1-h).")
    print("Here a plus following parentheses denotes positive part. Censoring adds the indicated descent to the loss gradient.")
    print("N native. U upper, D lower label-only correction removed. V old mean rescue. B normalized V. A active mean. S self.")
    print("F native final mask in correction. Y frozen mask with donor norm. G active-state direction with donor norm. R reverse G.")
    print("H uses donor sign on active-state direction. I integrated. Z restore integrated. J generic direction with live integrated norm.")
    print("J and pressure are model forecasts. The dynamic field uses new data and correctly specified learning outside the edit.")
    print("P8 L restores only earlier-position differences, O rescales them to the full contrast norm. B rescales the last-versus-earlier mean component.")


if __name__=="__main__":
    header()
    print("Cut/forecast digest",digest(read_frozen()))
    show({k:data("score-"+k) for k in GROUPS})
