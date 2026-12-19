"""Preserve the pre-intervention Adam moments and verify the archived cut."""
from acquire import *
from experiment import native_array

if __name__=='__main__':
    w = native_array()
    z = combined('ordinary',['cut'])[0]
    np.testing.assert_array_equal(z[:,0],w[:,GRID.index(CUT)])
    put(HERE/'moments.npz',m=z[:,1],v=z[:,2])
