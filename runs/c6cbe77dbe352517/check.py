"""Small mechanical checks, independent of the held outcomes."""
import os

import numpy as np
from scipy.linalg import eig

from assay import AGES, Assay, Frame, Panel, archive
from features import CYCLE, raw_step, same_arc, swaps
from phase import (ANGLE, F, K, angle_matrix, delta, forward, length, paired,
                   permute_matrix, run_net, target_shift)


def audit(w, x, b, rng):
    g = Frame(w,b,1879710)
    n = len(x)
    a,R,O=w
    h=forward(w,x[:,:K])
    q=g.read(h)
    assert np.allclose(g.write(q),h,atol=1e-10)
    assert np.array_equal((forward(w,x[:,K:],h) @ O.T).argmax(1),run_net(w,x))
    scale=np.exp(rng.uniform(-2,2,16))
    order=rng.permutation(16)
    change=(scale*a,scale[:,None]*R/scale,O/scale+rng.normal(size=16))
    alt=(change[0][order],change[1][np.ix_(order,order)],change[2][:,order])
    r=Frame(alt,b,1879710)
    h2=forward(alt,x[:,:K])
    np.testing.assert_allclose(h2,(h*scale)[:,order],atol=1e-10)
    q2=r.read(h2)
    worst=0.
    for U,V in [(g.U,r.U),(g.V,r.V),(g.head,r.head),(g.gaussian,r.gaussian),
                (g.half,r.half),(g.two_moments,r.two_moments),(g.readback,r.readback)]:
        for A in [angle_matrix(ANGLE),angle_matrix([0,np.pi/2,0]),permute_matrix(CYCLE)]:
            M=np.kron(np.eye(U.shape[1]//6),A)
            dp,dm,sp,sm=paired(q,U,M,rng)
            for z in (dm,sp,sm):
                np.testing.assert_allclose(length(z),length(dp),atol=1e-10)
                np.testing.assert_allclose(length(q+z),length(q),atol=1e-10)
            np.testing.assert_allclose(dp,delta(q,U,M),atol=1e-10)
            np.testing.assert_allclose(dp+dm,sp+sm,atol=1e-10)
            diff=delta(q2,V,M)-dp[:,order]
            worst=max(worst,abs(diff).max())
            assert np.array_equal((forward(w,x[:,K:],g.write(q+dp)) @ O.T).argmax(1),
                                  (forward(alt,x[:,K:],r.write(q2+delta(q2,V,M))) @ alt[2].T).argmax(1))
    assert worst<1e-6,worst
    donor = q[::-1]
    dx,_,_,rev=swaps(q,donor,g.V)
    swapped=swaps(q,donor,g.haar)[0]
    for z in (rev,same_arc(q,g.V,swapped,dx)):
        np.testing.assert_allclose(length(dx),length(z),atol=1e-9)
        np.testing.assert_allclose(length(q),length(q+z),atol=1e-9)
    if g.raw:
        val,left,right=eig(R,left=True)
        ev=g.raw[0][0]
        i=abs(ev-val).argmin()
        v=right[:,i]
        u=left[:,i].conj()
        expected=2*np.real((((h-g.mu)@u)/(u@v))[:,None]*v*(ev.conj()/abs(ev)-1))
        np.testing.assert_allclose(raw_step(h,g,1,g.raw[0]) @ g.unwhite.T,expected,atol=1e-9)
    return worst


if __name__=="__main__":
    rng=np.random.default_rng(1879700)
    b=rng.normal(size=(8192,10))
    x=rng.normal(size=(512,10))
    np.testing.assert_allclose(permute_matrix(target_shift(1)),angle_matrix(ANGLE),atol=1e-14)
    np.testing.assert_allclose(F@F.T,np.eye(K)-1/K,atol=1e-14)
    errors=[audit(archive(i,step),x,b,rng) for i in range(5) for step in AGES+(2**20,)]
    errors.append(audit(archive(0,0),x,b,rng))
    print("26 archive models, 7 frames, 3 transforms, exact argmax preserved; max |gauge residual|",max(errors))
    print("sham, opposite and Haar doses, radii, closed-cycle identities and left/right mode audit pass")
    print("threads",len(os.listdir('/proc/self/task')))
