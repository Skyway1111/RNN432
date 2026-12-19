"""Intervene on cross terms between uses of R in the probability feedback."""
import sys
import numpy as np

from az import field, response
from base import AGE, END, R, ROOT, digest, panel, read, stamp, write
from flow import ETA, Point, inputs, inv, matrices, step
from lesson import triple
from predict import design
from report import CI, N
from routes import KINDS, fields, gram, transfer

FILE = ROOT/"cross.npz"
CASES = ("tied","separate","reverse")


def grams(w,x):
    plus,minus = np.zeros((2,256,256))
    for chunk in np.split(x,8):
        p,jac = response.jacobian(w,chunk)
        h = field.states(w,chunk)[0]
        b = (h[-1][:,None]>0)*w.Wo
        last = (b[:,:,:,None]*h[-2][:,None,None]).reshape(len(p),10,256)
        j = jac[:,:,R]
        for out,raw in ((plus,j),(minus,2*last-j)):
            v = raw-np.einsum("mn,mnd->md",p,raw)[:,None]
            v *= np.sqrt(p)[:,:,None]
            rows = v.reshape(-1,256)
            out += rows.T@rows
    return np.stack((plus,(plus+minus)/2,minus))/len(x)


def forecast(i):
    w,_,v = read("start",i)["state"]
    pre = read("prior",i)
    raw = grams(matrices(w),design(panel(i,2),12))
    if pre["stability"]<=36:
        np.testing.assert_allclose(pre["H"][R,R],raw[0],atol=1e-10)
    diag = raw.diagonal(axis1=1,axis2=2)
    scale = np.sqrt(np.divide(diag[0],diag,out=np.zeros_like(diag),where=diag!=0))
    m = raw*scale[:,None]*scale[:,:,None]
    err = max(abs(h.diagonal()-diag[0]).max() for h in m)
    assert err<1e-9
    a = np.sqrt(inv(v,0)[R])
    eig,q = np.linalg.eigh(m*np.outer(a,a))
    assert eig.min()>-1.e-7
    factor = max(1.,eig.max()*max(ETA[:END])/36.)
    m /= factor
    u = fields(pre["mean"])[:,:,R]*a
    guess = []
    for values,basis in zip(eig/factor,q):
        d = ((u@basis)*transfer(values,AGE)[-1])@basis.T
        guess.append([gram(*b) for b in d])
    write("crossPred",i,m=m,scale=scale,prior=np.array(guess),check=np.array([err,factor,eig.max(),eig.min()]))


def intervene(i):
    state = read("start",i)["state"]
    pred = read("matched2_",i)
    a = np.sqrt(inv(state[2],0)[R])
    m = read("crossPred",i)["m"]
    # Three feedback rules, two teachers, two uses and two doses.
    live = np.broadcast_to(state[:,None,None,None,None,R],(3,3,2,2,2,256)).copy()
    for t,(x,y) in enumerate(inputs(i,2,END)):
        g = pred["g"][t]
        full,last = Point(state[0],x).force(triple(x),"T",split=True)
        direct = pred["last"][t]
        f = np.stack([[direct,pred["f"][t,R]-direct],[last,full[R]-last]])
        d = live[0]-state[0,R]
        feedback = (d.reshape(3,8,256)@m).reshape(d.shape)
        signal = g[R]+feedback-f[:,:,None,:]*np.array([1.,-1.])[:,None]
        live = step(live,signal,t)
        state = step(state,g,t)
    np.testing.assert_array_equal(state,pred["w"][-1])
    d = .5*(live[0,...,0,:]-live[0,...,1,:])/a
    result = np.array([[gram(*pair) for pair in case] for case in d])
    write("crossObs",i,response=result)


def collect(i):
    u = read("crossPred",i)
    return dict(guess=u["prior"],check=u["check"],actual=read("crossObs",i)["response"])


def report(a,dev):
    c = CI(len(a["actual"]),dev)
    L,M = c.line,c.avg
    print("cross diag error, max scale reduction factor, largest and smallest mode",
          *a["check"].max(0)[:3],a["check"][:,3].min(),"scaled",np.sum(a["check"][:,1]>1.))
    for j,kind in enumerate(KINDS):
        guess = a["guess"][:,:,j,3]
        actual = a["actual"][:,:,j,3]
        for h,k in enumerate(CASES):
            L(kind+" "+k+" predicted",M(guess[:,h]))
            L(kind+" "+k+" observed",M(actual[:,h]))
            L(kind+" "+k+" MAE",M(abs(guess[:,h]-actual[:,h])))
        for h,k in ((1,0),(2,1),(2,0)):
            name = kind+" "+CASES[h]+" minus "+CASES[k]
            diff = actual[:,h]-actual[:,k]
            L(name+" predicted",M(guess[:,h]-guess[:,k]))
            L(name+" observed",M(diff))
            print(name,"positive change",np.sum(diff>0),"of",len(actual))
        print(kind,"strict negatives by arm",np.sum(actual<0,axis=0))
        if not dev:
            with np.load(ROOT/"evidence.npz") as z:
                native = z[f"comp/128/{kind}/actual"][:,3]
                L(kind+" R only tied minus native",M(actual[:,0]-native))
                if j==0:
                    L("V R only minus all H",M(actual[:,0]-z["comp/128/feedback/H"][:,3]))


if __name__=="__main__":
    mode = sys.argv[1]
    if mode=="lock":
        for k in sys.argv[2:]:
            stamp(k,N)
    elif mode in ("forecast","test","first"):
        for i in map(int,sys.argv[2:]):
            if mode!="test":
                forecast(i)
            if mode!="forecast":
                intervene(i)
    elif mode in ("dev","collect","recount","audit"):
        ids = [-13] if mode=="dev" else [0] if mode=="audit" else range(N)
        rows = [collect(i) for i in ids]
        data = {k:np.array([v[k] for v in rows]) for k in rows[0]}
        print("cross terms",len(rows),digest(data))
        if mode!="dev":
            if mode=="collect" and not FILE.exists():
                np.savez_compressed(FILE,**data)
            with np.load(FILE) as z:
                for k,v in data.items():
                    np.testing.assert_array_equal(z[k][:len(rows)],v)
        if mode!="audit":
            report(data,mode=="dev")
    else:
        raise ValueError(mode)
