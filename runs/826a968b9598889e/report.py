"""Paired inference and raw diagnostic tables. Only starts are resampled."""
import sys

import numpy as np

from account import ERROR,REPLACE
from archive import data,load
from base import POST,T,TIMES,digest
from score import EVAL,NATIVE,DIRECT,NUMERIC,VISITS
from specific import SITES
from tangent import CURVES,DOSES,OBJECTIVES
from trial import AUX


def ratio(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y!=0)


def mean(x):
    return x.reshape(len(x),-1).mean(1)


def loss(x,y=0):
    return mean(((x-y)[...,1:])**2)


def diagonal(x):
    return x[:,[0,1],[0,1]]


def direct(x):
    return x[:,:,1]-x[:,:,0]


def common(x):
    return x[:,1]-x[:,0]


def totals(c):
    return c.reshape(len(c),-1,4).sum(1)


def f1(c):
    return ratio(2*c[...,0],c[...,1]+c[...,2])


def sign(x,y):
    return .5+.5*np.sign(x)*np.sign(y)


class Report:
    def __init__(self,n,seed):
        rng = np.random.default_rng(seed)
        size = 20000
        i = rng.integers(0,n,(size,n))
        self.weights = np.bincount((i+n*np.arange(size)[:,None]).ravel(),minlength=size*n).reshape(size,n)/n
        self.tests = []

    def line(self,name,x,y=None,*,test=None,fun=None):
        x = np.asarray(x)
        if y is not None:
            x = np.column_stack((x,y))
            fun = lambda a: ratio(a[...,0],a[...,1])
        if fun is None:
            x = mean(x)
            fun = lambda a: a
        central = fun(x.mean(0))
        draws = fun(self.weights @ x)
        lo,hi = np.quantile(draws,[.025,.975])
        flag = ""
        if test:
            group,op,bound = test
            passed = (lo>bound if op==">" else hi<bound)
            self.tests.append((group,name,passed))
            flag = " "+group+(" PASS " if passed else " MISS ")+op+str(bound)
        print(f"{name:53s} {central: .8f} [{lo: .8f}, {hi: .8f}]"+flag)
        return central

    def compare(self,name,a,b,*,test=None):
        x = np.column_stack((totals(a),totals(b)))
        return self.line(name,x,fun=lambda c:f1(c[...,:4])-f1(c[...,4:]),test=test)

    def ordered(self,name,a,*,test=None):
        return self.line(name,totals(a),fun=f1,test=test)


def primary(r,d):
    z = d["score_L"]
    q = d["score_dynamic"]
    f = d["pred_first"]
    k = d["pred_s"]
    h = d["pred_L"][:,0,None]
    fits = d["pred_L"][:,2:4]
    sec = d["pred_L"][:,8:10]
    n = diagonal(z)
    t = diagonal(q)
    a = d["score_natPairs"]
    b = d["score_dirPairs"]
    print("\nPRIMARY")
    r.line("P1 k projection",k[:,1]-k[:,0],test=("P1",">",.10))
    r.line("P1 direct L(1)",direct(z)[...,1],test=("P1","<",-.025))
    r.line("P1 first finite gradient sign",sign(direct(f),direct(z)[...,1]),test=("P1",">",.80))
    r.line("P1 frozen denominator direct L(1)",direct(d["score_fixed"])[...,1],test=("P1","<",-.025))
    r.line("P2 Z BFGS/H",loss(sec[:,0],n[:,0]),loss(h[:,0],n[:,0]),test=("P2","<",.55))
    r.line("P2 BFGS/swapped",loss(sec,n),loss(sec[:,::-1],n),test=("P2","<",.80))
    r.line("P2 BFGS/scalar",loss(sec,n),loss(fits,n),test=("P2","<",.95))
    r.line("P2 direct BFGS/zero",loss(direct(z),sec[:,1:2]-sec[:,0:1]),loss(direct(z)),test=("P2","<",.85))
    r.line("P3 direct dynamic/zero",loss(direct(z),direct(q)),loss(direct(z)),test=("P3","<",.35))
    r.line("P3 common dynamic/zero",loss(common(z),common(q)),loss(common(z)),test=("P3","<",.50))
    r.line("P3 native dynamic/scalar",loss(t,n),loss(fits,n),test=("P3","<",.30))
    r.line("P4 differential teacher changes",b[...,0,2]/EVAL,test=("P4",">",.02))
    r.ordered("P4 native dynamic blind F1",a[...,0,:],test=("P4",">",.38))
    r.compare("P4 native dynamic minus BFGS blind",a[...,0,:],a[...,3,:],test=("P4",">",.06))
    r.ordered("P4 direct dynamic conditional F1",b[...,4,:],test=("P4",">",.30))
    r.compare("P4 direct conditional gain over BFGS",b[...,4,:],b[...,5,:],test=("P4",">",.08))


def supplements(r,d):
    a = d["score_auxPairs"]
    b = d["sparse_sitePairs"]
    c = d["score_L"]
    print("\nSUPPLEMENTS")
    for name,op,bound in (("gate",">",.78),("smooth","<",.32),("pair",">",.68),
                          ("unit",">",.50),("pred",">",.52)):
        v,j = (a,AUX.index(name)) if name in AUX else (b,SITES.index(name))
        r.ordered("P5 "+name+" F1",v[...,j,:],test=("P5",op,bound))
    for name,bound in (("early",.18),("omit",.08)):
        r.compare("P5 unit minus "+name,b[...,SITES.index("unit"),:],b[...,SITES.index(name),:],
                  test=("P5",">",bound))
    r.compare("P5 forecast input minus time reversal",a[...,AUX.index("pred"),:],a[...,AUX.index("time"),:],
              test=("P5",">",.15))
    h = d["pred_L"][:,0]
    anchor = d["anchor_anchor"][:,1]
    n = anchor[:,:2]
    modal = d["tangent_proj"][:,:2]
    r.line("P6 .125 copy H/zero",loss(anchor[:,2],h),loss(anchor[:,2]),test=("P6","<",.08))
    r.line("P6 .125 Z H/zero",loss(anchor[:,0],h),loss(anchor[:,0]),test=("P6",">",.35))
    r.line("P6 .125 Z H error tied/free masks",loss(anchor[:,3],h),loss(anchor[:,0],h),test=("P6","<",.12))
    r.line("P6 .125 Z,N projected/H",loss(n,modal),loss(n,h[:,None]),test=("P6","<",.70))
    r.line("P6 .125 Z,N projected/swapped",loss(n,modal),loss(n,modal[:,::-1]),test=("P6","<",.80))
    errors = {name: d["account_repl"][:,:,j]-diagonal(c) for j,name in enumerate(REPLACE)}
    for u,model,other,bound in ((0,"gate","H",.35),(0,"gate","prob",.65),(1,"drift","H",.60)):
        r.line("P7 "+"ZN"[u]+" "+model+"/"+other,loss(errors[model][:,u]),loss(errors[other][:,u]),
               test=("P7","<",bound))


def waveform(r,d,prefix):
    print("\nWAVEFORMS",prefix)
    x = d[prefix+"_L"]
    pred = d["pred_L"]
    y = d[prefix+"_dynamic"]
    constant = d["dev_curve"][None]
    z = diagonal(x)
    b = diagonal(y)
    sec = pred[:,8:10]
    h = pred[:,0,None]
    print("t observed ZZ ZN NZ NN | dynamic ZZ ZN NZ NN | H BFGS_Z BFGS_N | mean D mean C")
    for j in range(17):
        print(j,*[f"{z:.6f}" for z in np.r_[x[...,j].mean(0).ravel(),y[...,j].mean(0).ravel(),
                h[...,j].mean(),sec[...,j].mean(0),direct(x)[...,j].mean(),common(x)[...,j].mean()]])
    for u,name in enumerate("ZN"):
        truth = z[:,u]
        base = loss(truth,pred[:,0])
        r.line(name+" L²",loss(truth))
        r.line(name+" H MSE",base)
        r.line(name+" H/zero",base,loss(truth))
        r.line(name+" H beats zero (starts)",(base<loss(truth)).astype(float))
        for k,v in (("H",pred[:,0]),("fit",pred[:,2+u]),(".7H",pred[:,1]),
                    ("projection",pred[:,4+u]),("probability",pred[:,6]),("copy",pred[:,7]),
                    ("BFGS",sec[:,u]),("opposite secant",sec[:,1-u]),
                    ("no mask contrast secant",pred[:,10+u]),("prob+mask secant",pred[:,12+u]),
                    ("dev mean",constant[:,u,u]),("projected",d["tangent_proj"][:,u]),
                    ("dynamic",b[:,u]),("other U",y[:,1-u,u]),("other V",y[:,u,1-u])):
            if k!="H":
                r.line(name+" "+k+" /H",loss(truth,v),base)
            r.line(name+" "+k+" L sign",sign(v[...,1:],truth[:,1:]))
        r.line(name+" dynamic vs fitted",loss(truth,b[:,u]),loss(truth,pred[:,2+u]))
        err = loss(truth,b[:,u])
        print(name,"dynamic largest SSE fraction",np.round(err.max()/err.sum(),7),"id",d["index"][err.argmax()])
    du,cu = direct(x),common(x)
    for name,actual,estimated in (("D",du,direct(y)),("C",cu,common(y)),
            ("native",z[:,1]-z[:,0],b[:,1]-b[:,0])):
        r.line(name+" power",loss(actual))
        r.line(name+" forecast/zero",loss(actual,estimated),loss(actual))
        r.line(name+" forecast sign",sign(estimated[...,1:],actual[...,1:]))
    r.line("D sign +1 integrated Adam",sign(direct(d["pred_first"]),du[...,1]))
    r.line("D MSE dynamic / BFGS",loss(du,direct(y)),loss(du,sec[:,1:2]-sec[:,0:1]))
    r.line("D MSE BFGS / zero",loss(du,sec[:,1:2]-sec[:,0:1]),loss(du))
    r.line("D MSE fit / zero",loss(du,pred[:,3:4]-pred[:,2:3]),loss(du))
    r.line("D MSE projected / zero",loss(du,d["tangent_proj"][:,1:2]-d["tangent_proj"][:,0:1]),loss(du))
    r.line("D MSE projected gate only / zero",loss(du,d["tangent_proj"][:,3:4]-d["tangent_proj"][:,2:3]),loss(du))
    r.line("native dynamic vs fit",loss(z,b),loss(z,pred[:,2:4]))
    r.line("native dynamic/D exchanged",loss(z,b),loss(z,diagonal(y[:,:,::-1])))
    r.line("native dynamic/C exchanged",loss(z,b),loss(z,diagonal(y[:,::-1])))
    r.line("four cells dynamic/V exchanged",loss(x,y),loss(x,y[:,:,::-1]))
    r.line("four cells dynamic/U exchanged",loss(x,y),loss(x,y[:,::-1]))
    r.line("four cells dynamic/dev mean",loss(x,y),loss(x,constant))
    delta = z[:,1]-z[:,0]
    add = du.mean(1)
    drift = cu.mean(1)
    np.testing.assert_allclose(delta,add+drift,atol=1e-12)
    for name,component in (("direct",add),("drift",drift)):
        r.line("native signed "+name+" share",mean((delta*component)[:,1:]),loss(delta))
        r.line("native "+name+" power/native",loss(component),loss(delta))
    r.line("D x C interaction power vs D",loss(du[:,1]-du[:,0]),loss(du))
    r.line("D1 mean",du[...,1])
    r.line("C1 mean",cu[...,1])


def exact(r,d,prefix):
    print("\nORDERED PAIRS",prefix)
    for key,names in (("natPairs",NATIVE),("dirPairs",DIRECT)):
        raw = d[prefix+"_"+key]
        print(key,"time, method, hits predicted observed both changed | precision recall F1")
        for j,label in enumerate((*TIMES,"pooled")):
            for k,name in enumerate(names):
                a = raw[...,k,:] if label=="pooled" else raw[:,:,j,k]
                c = totals(a).sum(0)
                print(label,name,*c,("%.6f %.6f %.6f"%(ratio(c[0],c[1]),ratio(c[0],c[2]),f1(c))))
        for k,name in enumerate(names):
            r.ordered(key+" "+name,raw[...,k,:])
        r.line(key+" change rate", raw[...,0,2]/EVAL)
        r.compare(key+" dynamic - BFGS",raw[...,0,:],raw[...,names.index("BFGS"),:])
        r.compare(key+" dynamic - other U",raw[...,0,:],raw[...,names.index("wrongU"),:])
        if key=="dirPairs":
            r.compare("known B_Z dynamic - BFGS",raw[...,4,:],raw[...,5,:])
        for u,name in enumerate("ZN"):
            r.ordered(key+" "+name+" dynamic",raw[:,u,:,0,:])
            r.ordered(key+" "+name+" conditional",raw[:,u,:,9 if key=="natPairs" else 4,:])
        if prefix=="score":
            c = d["count_repeated"][:,:,:,int(key=="dirPairs")]
            r.ordered(key+" true independent stream",c)
            r.compare(key+" dynamic - true independent",raw[...,0,:],c)


def behavior(r,d,prefix):
    print("\nACTUAL LEARNING",prefix)
    b,directs,mem = (d[prefix+"_"+k] for k in ("behavior","direct","memory"))
    print("case t"," ".join(NUMERIC))
    for u,teacher in enumerate("ZN"):
        for name,z in ((teacher+"Z",b[:,u,0]),(teacher+"N",b[:,u,1]),(teacher+" direct",directs[:,u])):
            for j,t in enumerate(VISITS):
                print(name,t,*[f"{v:.7f}" for v in z[:,j].mean(0)])
        for j in (2,4,6):
            t = VISITS[j]
            for k in (1,2,3+u,5+u,7+2*u,8+2*u):
                r.line(teacher+" native "+str(t)+" "+NUMERIC[k],b[:,u,u,j,k])
                r.line(teacher+" direct "+str(t)+" "+NUMERIC[k],directs[:,u,j,k])
            for v in (0,1):
                count = mem[:,u,v,j,u]
                label = teacher+"ZN"[v]+" +"+str(t)
                r.line(label+" old U errors stable",count[:,1],count[:,0])
                r.line(label+" old U errors returned",count[:,2],count[:,0])
                r.line(label+" same given stable U error",count[:,3],count[:,1])
    for j,t in enumerate(VISITS[1:],1):
        r.line("direct answer change +"+str(t),directs[:,:,j,1])
    r.line("direct change +64/+16",mean(directs[:,:,6,1]),mean(directs[:,:,4,1]))


def causes(r,d):
    print("\nGRADIENT EDITS")
    actual = d["score_L"]
    base = diagonal(actual)
    ref = actual[:,[0,1],[1,0]]
    diff = loss(direct(actual))
    p = d["pred_s"]
    for k,name in enumerate(("Z","N","probability","copy","smooth Z","smooth N","gate Z","gate N")):
        r.line(name+" force projection",p[:,k])
    r.line("signed mask k",p[:,7]-p[:,6])
    r.line("signed smooth k",p[:,5]-p[:,4])
    r.line("share of starts k>0",(p[:,1]>p[:,0]).astype(float))
    r.line("direct frozen-live MSE / direct",loss(direct(d["score_fixed"]),direct(actual)),diff)
    r.line("native fixed-live MSE / native",loss(diagonal(d["score_fixed"]),base),loss(base))
    r.line("copy H error / zero",loss(d["score_copy"],d["pred_L"][:,0]),loss(d["score_copy"]))
    r.line("copy BFGS error / zero",loss(d["score_copy"],d["pred_L"][:,15]),loss(d["score_copy"]))
    force = d["force"]
    r.line("instantaneous blind k residual/actual",mean(force[...,0]+force[...,1]-2*force[...,2]),mean(force[...,0]))
    r.line("instantaneous reversed k residual/actual",mean(force[...,0]+force[...,1]-2*force[...,3]),mean(force[...,0]))
    r.line("forecast force energy / actual",mean(force[...,1]),mean(force[...,0]))
    print("method | pooled counts, F1 by +4,+8,+16, L MSE vs crossed / D power, effective dose, step energy vs target")
    step = d["motion"][:,[0,1],[2,1]]
    for methods,x,pair,cost in ((AUX,d["score_aux"],d["score_auxPairs"],d["score_costs"]),
                                (SITES,d["sparse_siteL"],d["sparse_sitePairs"],d["sparse_siteCost"])):
        for j,name in enumerate(methods):
            c = pair[...,j,:]
            e = loss(x[:,:,j],ref)
            wt = cost[:,:,j,:,0 if methods==SITES else 1]
            st = cost[:,:,j,:,-1]
            print(name,*totals(c).sum(0),*np.round(f1(c.sum((0,1))),5),round(e.mean()/diff.mean(),5),
                  round(wt.mean()/force[...,0].mean(),6),round(st.mean()/step.mean(),6))
            r.ordered(name+" F1",c)
            r.line(name+" MSE / direct power",e,diff)
    for j in ("count","blind","unitNorm","pair"):
        pairs = d["sparse_sitePairs"]
        r.compare("unit F1 minus "+j,pairs[...,SITES.index("unit"),:],pairs[...,SITES.index(j),:])
    for alt in ("sign","project","norm","sec","gain","blindSign","time","open"):
        pairs = d["score_auxPairs"]
        r.compare("blind input F1 minus "+alt,pairs[...,AUX.index("pred"),:],pairs[...,AUX.index(alt),:])
    print("\nTERMINAL GATES")
    site = d["sites_site"]
    j = d["sites_j"].astype(int)
    ix = np.arange(len(site))
    part = d["sites_part"]
    val = part.sum(1)
    for k in range(10):
        r.line(f"token {k+1} gate sum",site[:,k].sum(1))
    r.line("tokens 9+10 contribution",site[:,8:].sum((1,2)))
    r.line("j on tokens 9+10",site[ix,8,j]+site[ix,9,j])
    r.line("token 10 exact integrated",val.sum(1))
    r.line("token 10 selected j",val[ix,j])
    for k in ("count","blind"):
        alt = d["sites_"+k].argmax(1)
        r.line("selection same as "+k,(j==alt).astype(float))
        r.line("token 10 "+k,val[ix,alt])
    for k in range(8):
        r.line("token 10 sector "+str(k),part[:,k].sum(1))
    r.line("token 10 rank >4",part[:,0].sum(1))
    r.line("token 10 rank <=4",part[:,1:].sum((1,2)))
    r.line("token 10 rank ==2",part[:,5].sum(1))
    r.line("token 10 rank ==1",part[:,6:].sum((1,2)))


def local_errors(r,d):
    print("\nLINEARIZATION ERROR")
    y = d["score_L"]
    h = d["pred_L"][:,0]
    shock = d["account_parts"]
    print("maximum closure residual",d["account_closure"].max())
    print("site and time fixed from release. Residual shares can be negative")
    for u in (0,1):
        target = y[:,u,u]
        err = target-h
        sse = loss(err)
        name = "ZN"[u]
        for j,k in enumerate(ERROR):
            e = shock[:,u,u,j]
            r.line(name+" "+k+" signed share",mean((e*err)[:,1:]),sse)
            r.line(name+" "+k+" power",loss(e),sse)
        x = d["account_repl"][:,u]
        counts = d["account_replPairs"][:,u]
        base = loss(x[:,0],target)
        for j,k in enumerate(REPLACE):
            r.line(name+" "+k+" / H-d learning",loss(x[:,j],target),base)
            r.ordered(name+" "+k+" native exact F1",counts[:,:,j])
        r.line(name+" prob+gate / oracle length",loss(x[:,6],target),loss(x[:,8],target))
        r.compare(name+" prob+gate F1 - oracle length",counts[:,:,6],counts[:,:,8])
    print("\nANCHORED CONTROLS")
    sec = d["tangent_tangent"]
    z = d["tangent_proj"]
    l = d["tangent_scalar"]
    for k,name in enumerate(CURVES):
        r.line(name+" restoring projection",l[:,k])
    k1 = l[:,1]-l[:,0]
    k2 = l[:,7]-l[:,6]
    r.line("local k projection",k1)
    r.line("1/8 secant k projection",k2)
    r.line("local k sign vs 1/8",sign(k1,k2))
    r.line("1/8 k MSE local / zero",mean((k1-k2)**2),mean(k2**2))
    for j,dose in enumerate(DOSES):
        n = str(dose)+" "
        a = d["anchor_anchor"][:,j]
        c = d["anchor_anchorPairs"][:,j]
        m = d["anchor_modalPairs"][:,j]
        for k,name in enumerate(OBJECTIVES):
            r.line(n+name+" H / zero",loss(a[:,k],h),loss(a[:,k]))
            r.ordered(n+name+" H F1",c[:,k])
        native = a[:,:2]
        b = loss(native,h[:,None])
        for name,cx in (("projected",z[:,:2]),("proj gate",z[:,2:4]),("proj smooth",z[:,4:6]),
                        ("BFGS local",sec[:,:2]),("BFGS within",sec[:,2:4]),("BFGS boundary",sec[:,4:6]),
                        ("BFGS small",sec[:,6:8]),("BFGS full",d["pred_L"][:,8:10])):
            r.line(n+name+" / H",loss(native,cx),b)
            r.line(n+name+" direct / zero",loss(native[:,1]-native[:,0],cx[:,1]-cx[:,0]),loss(native[:,1]-native[:,0]))
        r.ordered(n+"projected conditional F1",m)
        r.compare(n+"projected minus H",m,c[:,:2])
    print("projected curvature eigenvalue extrema",d["tangent_eig"].min(),d["tangent_eig"].max())


def rows(d):
    t = diagonal(d["score_L"])
    h = d["pred_L"][:,0]
    dyn = diagonal(d["score_dynamic"])
    k = d["pred_s"]
    active = d["score_dirPairs"][:,:,:,0]
    anchors = d["anchor_anchor"][:,1]
    raw = np.column_stack([k[:,1]-k[:,0],direct(d["score_L"])[:,:,1].mean(1),loss(t[:,0]),
          loss(t[:,0],h),loss(t[:,1],h),loss(t,dyn),loss(direct(d["score_L"])),
          totals(active)[:,2]/(6*EVAL),f1(totals(active)),f1(totals(d["score_dirPairs"][:,:,:,4])),
          f1(totals(d["sparse_sitePairs"][:,:,:,SITES.index("unit")])),d["sites_j"],
          loss(anchors[:,0],h),loss(anchors[:,2],h),loss(anchors[:,:2],d["tangent_proj"][:,:2])])
    print("\nRAW per start. Undefined F1 is nan. Indices of selected units zero based")
    print("seed k D1 Zpower ZerrH NerrH dynErr Dpower Dchange DblindF1 DcondF1 unitF1 j smallZerrH smallCopyErrH smallModalErr")
    for j,v in zip(d["index"],raw):
        print(2020000+j,*[f"{x:.8g}" for x in v])


def report(d,dev=False):
    n = len(d["index"])
    print("INPUT digest",digest(d))
    print("starts",n,"recurrent clamp cap",int((d["mask_mode"]>36).sum()),
          "release cap",int((d["pred_top"][:,0]*max(POST[:T])>36).sum()))
    print("BFGS fallback counts",np.sum(~d["pred_valid"],0),"tangent",np.sum(~d["tangent_valid"],0))
    print("independent max recount",d["count_err"].max())
    print("development calibration",d["dev_scale"])
    r = Report(n,2039100 if dev else 2031000)
    primary(r,d)
    supplements(r,d)
    for key in ("P1","P2","P3","P4","P5","P6","P7"):
        passed = [x[2] for x in r.tests if x[0]==key]
        print("checks",key,sum(passed),"/",len(passed))
    for key in ("score","repScore"):
        waveform(r,d,key)
        exact(r,d,key)
        behavior(r,d,key)
    causes(r,d)
    local_errors(r,d)
    rows(d)


if __name__=="__main__":
    dev = len(sys.argv)>1 and sys.argv[1]=="dev"
    report(data([-1]) if dev else load(),dev)
