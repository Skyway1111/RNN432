"""Transport the fitted policies under a change of units, with no refitting."""
import numpy as np
from cases import Data, GROUPS, Net, Prefix, ROOT, rng, weights
from learn import Rule
from report import load
from study import unpack


def gauge(net,p,s):
    return Net(net.a[p]*s,net.R[p][:,p]*s[:,None]/s,net.O[:,p]/s)


def check(group,limit=None):
    ids,ww = weights(group)
    archive = load('fit',group)
    worst = 0.
    n = limit or len(ids)
    for k in range(n):
        i = ROOT+4000+GROUPS[group][0]+k
        g = rng(i,97)
        net = Net.read(ww[k,0])
        d = len(net.a)
        p = g.permutation(d)
        s = np.exp2(g.integers(-4,5,d))
        m = gauge(net,p,s)
        data = Data(i,(64,256,32),len(net.O),90)
        x = data.full()
        rules = unpack(archive,k)
        r = rules['P']
        idx = np.r_[p,d+p,2*d]
        beta = r.beta[idx][:,p]/np.r_[s,s,1.][:,None]
        r2 = Rule('P',beta,r.scale[p]*s,r.step,r.dose,r.score)
        def apply(model,rule):
            f = Prefix(model,data.p)
            t = rule.shift(f)
            h = np.maximum(0.,data.inputs(f,model)+t[data.owner])
            return h@model.O.T
        z = apply(net,r)
        zm = apply(m,r2)
        tied = rules['tied'].edited(net)
        t2 = gauge(tied,p,s)
        for a,b in ((z,zm),(tied.feed(x)@tied.O.T,t2.feed(x)@t2.O.T)):
            worst = max(worst,abs(a-b).max())
            np.testing.assert_array_equal(a.argmax(1),b.argmax(1))
            np.testing.assert_allclose(a,b,atol=1.e-9,rtol=1.e-10)
    print('gauge',group,n,'all P and tied decisions unchanged, max logit error',worst)


if __name__=='__main__':
    import sys
    for g in 'ABCS':
        check(g,1 if 'quick' in sys.argv else None)
