"""Exact search over every ratio in each of two open cones. No random grids."""
from fractions import Fraction
import sys
import time

import numpy as np

import exact
from acquire import TEACHER, digest
from cube import CACHE
from summary import report, verdict

ANCHOR = (Fraction(2,3),Fraction(5,9),Fraction(8,9))


def classify(weights,teacher,base,verify=8):
    out = np.zeros((len(weights),2,3),bool)
    ratios = np.zeros((len(weights),2,4))
    for i,w in enumerate(weights):
        for j in (0,1):
            lo,hi,point = exact.search(w,teacher,j,full=True)
            out[i,j] = lo,hi,point is not None
            if i<verify or point and teacher!=2:
                rev = exact.search(w,teacher,j,True,True)
                assert (lo,hi,bool(point))==(rev[0],rev[1],bool(rev[2]))
            if point:
                margin = exact.certify(w,teacher,j,point)
                ratios[i,j] = *map(float,point),float(margin)
                if teacher!=2:
                    print('witness seed order v l h min',base+i,j,*ratios[i,j])
    return out,ratios


def main(root,mode,name):
    start=time.process_time()
    out = {}
    if mode=='fixed':
        f=dict(np.load(root/'fixed.npz'))
        age=8192
    else:
        age=int(mode)
        parts=sorted(root.glob('normal[0-9]*.npz'))
        f={k+mode:np.concatenate([np.load(file)[k+mode] for file in parts if k+mode in np.load(file)])
           for k in TEACHER}
    for key in name.split(','):
        lab=key[-1]
        w=f[key[0]+str(age)]
        tag=key+str(age)
        print('exact',mode,key,len(w),flush=True)
        hits,ratios=classify(w,TEACHER[lab],1980000)
        out[key+'hit']=hits
        out[key+'witness']=ratios
        vals={'lo':hits[:,0,0],'hi':hits[:,0,1],'joint':hits[:,0,2],
              'otherLo':hits[:,1,0],'otherHi':hits[:,1,1],'otherJoint':hits[:,1,2],
              'anyOrder':hits[:,:,2].any(1)}
        print('counts',*(f"{k}={int(v.sum())}" for k,v in vals.items()))
        report('P3-exact-'+tag,vals,{'anyOrder':('<',.02)} if key=='P' and age in (8192,16384) else {})
        print('CPU',time.process_time()-start,flush=True)
    verdict()
    print('search digest',digest(out))
    np.savez_compressed(root/('exact'+mode+name.replace(',','')+'.npz'),**out)


if __name__=='__main__':
    main(CACHE/sys.argv[1],sys.argv[2],sys.argv[3])
