"""Finite certificate for the slot-conditioned coupling, with a deliberately biased control."""
from itertools import permutations
import numpy as np


def enumerate_law():
    # For each fixed ordered value vector and deterministic choice of the two ranks,
    # the other eight slots stay untouched. Every row here has 8! equiprobable completions.
    original=np.array(list(permutations(range(10),2)))
    a,b=original.T
    code=10*a+b
    natural=np.sort(code)
    count=0
    sym,naive=[],[]
    for mask in range(1024):
        if mask.bit_count()!=5:continue
        color=np.array([bool(mask&(1<<i)) for i in range(10)])
        mass=np.zeros((2,10),int)
        for bit in [False,True]:
            def exchange(i,j):return (color[i]&color[j])|((color[i]!=color[j])&bit)
            yes=exchange(a,b)
            for t,swap in enumerate((yes,~yes)):
                c,d=np.where(swap,b,a),np.where(swap,a,b)
                np.testing.assert_array_equal(np.sort(10*c+d),natural)
                np.testing.assert_array_equal(exchange(c,d)^bool(t),swap)
                np.testing.assert_array_equal(np.where(swap,d,c),a)
                np.testing.assert_array_equal(np.where(swap,c,d),b)
                mass[t]+=np.bincount(a[swap],minlength=10)
                sym.append(color[c].sum())
                count+=len(c)
        np.testing.assert_array_equal(mass[0],np.where(color,13,5))
        np.testing.assert_array_equal(mass.sum(0),18)
        naive.append(color[np.where(color[a],b,a)].sum())
    assert count==252*90*2*2 and set(sym)=={45} and set(naive)=={20}
    print('balanced masks 252, slots 10, ordered endpoint placements 90, fair coin x 2, complement x 2')
    print('verified bijections and inverses on',count,'cases, each with 8! completions')
    print('exact conditional swap probabilities by own color 13/18, 5/18')
    print('mate targets favored side 45/90. Invalid treatment based on target alone gives 20/90.')


if __name__=='__main__':enumerate_law()
