"""Exact certificate for the first example double rescue. Interpret binary floats as rationals."""
from fractions import Fraction
from itertools import pairwise
import time

import numpy as np
from scipy.special import ndtr

from trial import HERE, NOISE, load, noisy

rational = np.vectorize(Fraction,otypes=[object])


def cells(w, x, q, lo, hi, change=0, unit=0):
    wi,wh,wo = w
    pieces = [(lo,hi,np.zeros((16,2),dtype=object),[])]
    for t,value in enumerate(x):
        new = []
        for a,b,h,masks in pieces:
            coeff = wh @ h + wi[:,None]*np.array([0,1] if t==q else [value,0])
            if t == 7:
                coeff[unit,0] += change
            cuts = sorted({a,b,*(-z/g for z,g in coeff if g and a < -z/g < b)})
            for left,right in pairwise(cuts):
                on = coeff @ [1,(left+right)/2] > 0
                new.append((left,right,coeff*on[:,None],[*masks,on]))
        pieces = new
    return [(a,b,wo @ h,np.stack(masks)) for a,b,h,masks in pieces]


def run(w, x, shift, q, r, noisy_case):
    wi,wh,wo = w = tuple(map(rational,w))
    lo,hi = x[q]-shift,x[q]+shift
    parts = cells(w,x,q,lo,hi)
    assert len(parts)==2
    changed = np.argwhere(parts[0][-1] != parts[1][-1])
    np.testing.assert_array_equal(changed,[[7,0]])
    print("Noisy" if noisy_case else "Clean", "rational cells, sole switch at zero-based t=7 unit 0")
    roots = []
    for a,b,out,mask in parts:
        bias,slope = out[q]-out[r]
        knot = -bias/slope
        inside = a < knot < b
        if inside:
            roots.append(knot)
        print("cell",float(a),float(b),"q-r intercept, slope",float(bias),float(slope),
              "switch inside",float(knot) if inside else "none", "gate on",mask[7,0])
        # On each side of the q-r crossing every pair margin is affine.
        points = [a,knot,b] if inside else [a,b]
        for u in points:
            y = out @ [1,u]
            assert max(y[q],y[r]) > max(y[j] for j in range(10) if j not in (q,r))
            if not noisy_case:
                assert y[q] > y[r]
    if not noisy_case:
        return parts[0][1]
    assert len(roots)==2 and roots[0] < x[q] < roots[1]
    # Replace only this gate by its endpoint mean at the center, then replay the true suffix.
    values = np.stack([x]*3)
    values[:,q] = [lo,x[q],hi]
    h = np.zeros((3,16),dtype=object)
    for v in values[:,:8].T:
        h = np.maximum(h @ wh.T+v[:,None]*wi,0)
    delta = (h[0]+h[2])/2-h[1]
    assert list(np.nonzero(delta)[0]) == [0] and delta[0]>0
    # Include unedited center and equal raw hidden-norm positive edits to every unit.
    a = np.vstack((h,h[1]+np.eye(16,dtype=int)*delta[0]))
    for value in x[8:]:
        a = np.maximum(a @ wh.T+value*wi,0)
    y = a @ wo.T
    m = y[:,q]-y[:,r]
    assert list(y[:4].argmax(1))==[q,r,q,q] and m[3] == (m[0]+m[2])/2
    print("Strict q,r,q segment winners (r has priority at the roots). "
          "Patch t=7 h0 by endpoint mean, no other change. Delta",float(delta[0]),
          "q-r margins left/center/right/patched",list(map(float,m[:4])),
          "same positive raw-norm edit to each remaining unit also restores",
          sum(y[4:].argmax(1)==q),"of 15. Hidden edits may be off-manifold.")


def move_threshold(w, x, shift, q, r, target):
    wi,wh,wo = w = tuple(map(rational,w))
    lo,hi = x[q]-shift,x[q]+shift
    base = cells(w,x,q,lo,hi)
    knot,mask = base[0][1], base[0][-1]
    rate = wh[0] @ (wi*mask[q])
    change = rate*(knot-target)
    assert change > 0
    print("Move t7 preactivation 0 by",float(change),"to match clean knot. "
          "Integrate error only over the displayed line under truncated normal, no population credit.")
    def miss(delta,unit=0):
        parts = cells(w,x,q,lo,hi,delta,unit)
        if delta==change and unit==0:
            assert target in [a for a,_,_,_ in parts]
        length = 0.
        for a,b,out,_ in parts:
            # Simultaneous win over all nine classes on this affine segment.
            for j,(z,g) in enumerate(out[q]-out):
                if g>0:
                    a=max(a,-z/g)
                elif g<0:
                    b=min(b,-z/g)
                elif z<0 or (z==0 and j<q):
                    b=a
            if b>a:
                length += ndtr(float(b))-ndtr(float(a))
        return 1-length/(ndtr(float(hi))-ndtr(float(lo)))
    original,fix,opposite = [miss(d) for d in (0,change,-change)]
    others = [miss(change,j) for j in range(1,16)]
    print("Line error original/target/opposite",original,fix,opposite,"other positive preactivation "
          "shifts min/mean",min(others),np.mean(others),"as good as target",sum(a<=fix for a in others))


def main():
    with np.load(HERE/"bend_example.npz") as z:
        assert int(z["copy"])==0 and int(z["sigmaIndex"])==0 and int(z["index"])==3104
        x,q,r,d = rational(z["x"]),int(z["q"]),int(z["r"]),Fraction(float(z["delta"]))
    print("Exploratory first example full oldR witness, row 3104. Binary float coefficients treated as exact. "
          "Cell boundaries printed rounded. Only x6 varies. Label and all input ranks are fixed.")
    assert x[r]<x[q]-d<x[q]+d<x[9] and list(x.argsort()[-3:])==[r,q,9]
    base = load("example")
    run(noisy(base,.002,1,NOISE)[0],x,d,q,r,True)
    target = run(base,x,d,q,r,False)
    move_threshold(noisy(base,.002,1,NOISE)[0],x,d,q,r,target)
    print("Witness CPU_s",time.process_time())


if __name__ == "__main__":
    main()
