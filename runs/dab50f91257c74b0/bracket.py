"""Out-of-block verification using adjusted fresh float64 iid sample counts."""
from time import process_time
import os
import sys

import numpy as np

from common import CAPS,ROOT,STREAM,dev,read,weights,write
from timing import MECH,direct,measured


def corrected(timing,paired):
    initial=timing["target"][0]
    out=np.zeros_like(initial)
    ok=initial[:,:,0]>0
    w=paired["times"][:,ok]
    ratio=np.median(w[...,0]/w[...,1],axis=(0,2))
    out[:,:,0][ok]=np.maximum(16,16*np.round(ratio*initial[:,:,0][ok]/16)).astype(int)
    raw=timing["timing"][16:,:4][:,ok,1]
    central=timing["verified"][:,0][:,ok,1,1]
    cold=np.median(raw/central,axis=0)
    out[:,:,1][ok]=np.maximum(16,16*np.round(initial[:,:,1][ok]*cold/16)).astype(int)
    return out


def run(test):
    timing=read(ROOT/"timing.npz")
    if test:
        w=timing["timing"][16:,:4,:,:,None]
        pair=dict(times=np.stack([w[:,:,:,0,:],timing["verified"][:,0,:,:,0,1,None]],-1))
    else:
        pair=read(ROOT/"paired.npz")
    center=corrected(timing,pair)
    rng=STREAM(2246010)
    ns=(16*np.round(center[None,...,None]*np.array([.55,1.,1.6])/16)).astype(int)
    order=timing["order"][32:48]
    load=[]
    raw=[]
    times=[]
    print("Calibration counts warm and one-off",center[:,:,0],center[:,:,1],flush=True)
    for j,i in enumerate(order[:1] if test else order):
        load.append(os.getloadavg())
        w=dev() if test else weights(1,i)
        if j%2:
            raw.append(direct(w,ns,rng,None)[0])
        times.append(measured(w,MECH,range(len(CAPS)),rng,True)[:4])
        if not j%2:
            raw.append(direct(w,ns,rng,None)[0])
        print(j,"load",load[-1][0],"CPU",process_time(),flush=True)
    if not test:
        write(ROOT/"bracket.npz",center=center,n=ns[0],load=np.array(load),order=order,
              iid=np.stack(raw),mech=np.stack(times))


if __name__=="__main__":
    run(sys.argv[1]=="dev")
