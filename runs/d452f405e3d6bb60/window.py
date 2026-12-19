from polar import *

SHIFTS=(-36,-12,-4,4,12,36)
FIXED=(0,32,64,96,128,160,192,256)


def transition(item,evt,model=5):
    """Binary search on the reduced deterministic forecast. No monotonicity assumed in the data."""
    lo,hi=0,384
    while hi-lo>1:
        mid=(hi+lo)//2
        pred=polar(item,evt,mid,model=model)
        if pred[-1,0]<0<pred[-1,4]: hi=mid
        else: lo=mid
    return hi
