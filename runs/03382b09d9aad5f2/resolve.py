"""Retry any unresolved 16x10 case at a larger cap. The original bracket remains in main.npz."""
from io import BytesIO
import numpy as np
from data import HERE,ROOT,Network,draw,models
from exact import Case,static_coeffs
from run import SPECS,save
from solve import Query


if __name__ == '__main__':
    seeds,w = models()
    with np.load(HERE/'main.npz') as f:
        undetermined = np.argwhere(f['counts'][...,0]==0)
    stream = BytesIO()
    for i,j,a in undetermined:
        age,spec,name = SPECS['main'][a]
        assert spec
        t = w[i,age]
        net = Network(t)
        p,x,y,meta = draw(ROOT+int(i),64)
        z,delta = net.prepare((p,x,y,meta))
        c = Case(static_coeffs(t),p[j,0],x[j],y[j])
        r = c.radius(spec)
        q = Query(c,net,z[j],delta[j]*spec/8,r,65535)
        proof = q.query(c.shared(r),None)
        sign,margin,leaves = c.check(r,BytesIO(proof))
        print('extended',seeds[i],j,name,'nodes',q.nodes,'fail',q.fail,'sign',sign,
              'verified margin/bound',margin,'leaves',leaves)
        stream.write(proof)
    save(HERE/'resolve.npz',cases=undetermined,proofs=np.frombuffer(stream.getvalue(),np.uint8))
