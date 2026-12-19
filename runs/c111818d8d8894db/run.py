"""Freeze on ordinary prefixes, then run interventions. See result.txt for environment."""
import argparse
from hashlib import sha256
import platform
import resource
import time

import numpy as np
import scipy
import torch

import clamp
from design import prepare, predict
from pulse import AGES, T, CACHE, read, save, digest, geometry, prefixes, seed
from trials import train

COUNT = 128
PHASES = dict(freeze=('bank','pred','pred2'), train=('trial','trial2','clamp'))


def freeze(i,check=False):
    for age,state in prefixes(i):
        b = prepare(geometry(i,age,state),i,age)
        p = predict(b,age)
        if check:
            from verify import continuity
            continuity(i,age,state,b,p)
        yield age, (b,p,predict(b,age,True))


def trials(i):
    for age in AGES:
        b = read('bank',i,age)
        p = read('pred',i,age)
        r = train(i,age,b)
        repeat = train(i,age,b,True)
        a = clamp.run(i,age,b,p)
        np.testing.assert_array_equal(r['FN'][0,:T],a['native'])
        yield age,(r,repeat,a)


def stage(phase,lo,hi,check=False):
    t = time.process_time()
    for i in range(lo,hi):
        gen = freeze(i,check) if phase=='freeze' else trials(i)
        for age,parts in gen:
            for key,bank in zip(PHASES[phase],parts,strict=True):
                if check:
                    assert digest(bank) == digest(read(key,i,age)), (key,i,age)
                else:
                    save(key,i,age,bank)
        if i==lo or (i+1)%8==0 or i+1==hi:
            print(phase,lo,i+1,'CPU seconds in block',round(time.process_time()-t,2),
                  'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)


def fingerprint(phase,n):
    for key in PHASES[phase]:
        h = sha256()
        for i in range(n):
            for age in AGES:
                h.update(digest(read(key,i,age)).encode())
        print(n,key,h.hexdigest(),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('check','freeze','train','hash0','hash1','score',
                                       'verify','cross0','cross1','switches','curvature','phase0','phase1','replay','all'))
    parser.add_argument('lo',nargs='?',type=int,default=0)
    parser.add_argument('hi',nargs='?',type=int,default=COUNT)
    args = parser.parse_args()
    print(platform.python_version(),np.__version__,scipy.__version__,torch.__version__,'seed',seed(args.lo,0))
    def do(name):
        return args.phase in (name,'all')
    if do('check'):
        from verify import preflight
        preflight()
    for j,phase in enumerate(('freeze','train')):
        if do(phase):
            stage(phase,args.lo,args.hi)
        if do('hash'+str(j)):
            fingerprint(phase,args.hi)
        if do("cross"+str(j)):
            import cross
            cross.run(("prep","trial")[j],args.lo,args.hi)
    if do('score'):
        from score import report
        report(args.lo,args.hi)
    if do('verify'):
        from verify import audit
        audit(args.lo,args.hi)
    if do("switches"):
        import switches
        switches.run(args.lo,args.hi)
    if do("curvature"):
        import curvature
        curvature.run(args.lo,args.hi)
    for j,mode in enumerate(("prep","trial")):
        if do("phase"+str(j)):
            import phase
            phase.run(mode,args.lo,args.hi)
    if do('replay'):
        for i in sorted(set((args.lo,(args.lo+args.hi)//2,args.hi-1))):
            for phase in PHASES:
                stage(phase,i,i+1,check=True)
            if (args.lo,args.hi)==(0,COUNT):
                from verify import replay_extra
                replay_extra(i)
            print('bitwise replay OK',seed(i,0))


if __name__ == '__main__':
    main()
