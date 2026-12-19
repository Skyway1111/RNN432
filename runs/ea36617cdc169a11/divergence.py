"""Post-hoc trace of precision sensitivity in two independent stock-kernel replays."""
import numpy as np

from az import overlap as o, tiny
from train import cpp, rates, NATIVE
from records import load
from replay import stock
from scores import strict, fscore, fmt


def native(t, state, X):
    s = state.copy(order="C")
    cpp().run(len(X), len(state), rates()[t:], X, s,
              np.tile(np.array(NATIVE,np.int32),(len(state),1)), np.zeros((len(state),7)))
    return s


def original(t, state, X):
    s = state.copy(order="C")
    o.advance(t,s,np.zeros(len(s),np.int32),X,np.zeros(len(X),np.int32))
    return s


def first_break(t, a, b, X, bound):
    for k, x in enumerate(X):
        u, v = native(t+k, a, x[None]), original(t+k,b,x[None])
        if np.max(abs(u-v)) > bound:
            def gates(w):
                h = np.maximum(0, w[:2,None]*x[0])
                return w[:2,None]*x[1]+w[2:6].reshape(2,2)@h
            pp = gates(a[0,0])
            qq = gates(b[0,0])
            out = ((pp>0)!=(qq>0))
            print("first step past",bound, t+k+1, "before and after max discrepancy",
                  fmt([np.max(abs(a-b)),np.max(abs(u-v))]),"toggled gates",out.sum(),
                  "min preactivation magnitude",np.min(abs(pp)))
            return
        a, b = u, v
    raise AssertionError("first discrepancy did not replay")


def trace(row):
    p = load("prefix")
    d = load("ordinary")
    s = int(p["seed"][row])
    atom = np.zeros((1,3,10))
    atom[0,0] = tiny.initial(s)
    b = stock(atom,s,0,[8192],0)[:,0]
    a = p["state"][row:row+1,-1].copy()
    print("audit",s,"8192 max error",np.max(abs(a-b)))
    rng = np.random.default_rng([s,1])
    todo = [1.e-8,1.e-4,.01,1.]
    t = 8192
    for j,stop in enumerate(d["stops"]):
        while t < stop:
            n = min(stop-t,256)
            X = rng.standard_normal((n,2,1024))
            u, v = native(t,a,X), original(t,b,X)
            while todo and np.max(abs(u-v))>todo[0]:
                first_break(t,a,b,X,todo.pop(0))
            a, b = u, v
            t += n
        ref = d["state"][row,j]
        np.testing.assert_allclose(a[0],ref,atol=1.e-12,rtol=1.e-12)
        w = np.stack([a[0,0],b[0,0]])
        h, tie = strict(w)
        print(t,"max W error",fmt(np.max(abs(w[0]-w[1]))),"oriented",o.oriented(w),
              "support",h,"tie",fmt(tie),"f",fmt(fscore(w)))
    for cand in w:
        print("terminal W",fmt(cand))


if __name__ == "__main__":
    trace(0)
    trace(5)
