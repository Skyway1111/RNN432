"""Checks used on a clean replay or during the initial register-and-train run."""
import sys
from time import process_time

import numpy as np
from az.field import pack,unpack
from az.model import W
from az.zoo import checkpoint
from archive import SEEDS
from spec import FIRST,STEPS,load
import train


def symmetry():
    from force import label
    w=checkpoint(1,2**24)
    rng=np.random.default_rng(972846)
    x=rng.normal(size=(1024,9))
    s=np.exp(rng.uniform(-1.,1.,size=16))
    p=rng.permutation(16)
    def transform(w,scale):
        return W(w.Wi[p]*scale,w.Wh[np.ix_(p,p)]*scale[:,None]/scale,
                 w.Wo[:,p]/scale)
    d,f=label(w,x)
    e,g=label(transform(w,s),x)
    ref=np.stack([pack(transform(unpack(v,16,10),1/s)) for v in f])
    err=max(abs(d-e),np.max(abs(ref-g)))
    print('Permutation and positive scaling D and contravariant B,L,O max',err)
    assert err<1e-11


def preflight():
    import checks,choice,conditional,polarity,dose,tails
    checks.native()
    checks.analytic()
    checks.response()
    symmetry()
    choice.check_high()
    conditional.check_mean()
    tails.check()
    train.prefix(972980)
    import predict
    predict.predict(972980)
    polarity.test()
    dose.check()


def replay(seed,end):
    import predict,conditional,polarity,dose
    for name,operation in [('fork',lambda:train.prefix(seed,True)),
                           ('pred',lambda:predict.predict(seed,True)),
                           ('out',lambda:train.suffix(seed,True)),
                           ('hout',lambda:train.suffix(seed,True,64,True)),
                           ('swap',lambda:conditional.swap(seed,end('swap'),True)),
                           ('ppred',lambda:polarity.predict(seed,True)),
                           ('pol',lambda:polarity.train(seed,end('pol'),True)),
                           ('dose',lambda:dose.run(seed,end('dose'),True))]:
        t=process_time()
        h=operation()
        print('replay',seed,name,'exact',h,'CPU',round(process_time()-t,3),flush=True)


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='preflight':
        preflight()
    elif cmd=='symmetry':
        symmetry()
    elif cmd=='replay':
        replay(FIRST,lambda key:int(STEPS[load(key,FIRST)['w'].shape[1]-1]))
    elif cmd=='compare':
        from archive import ARCHIVE,gather
        with np.load(ARCHIVE) as stored:
            np.testing.assert_array_equal(stored['seeds'],SEEDS)
            for stage in ('fork','out','hout','swap','pol','dose'):
                for key,rows in gather(stage).items():
                    np.testing.assert_array_equal(rows,stored[stage+'_'+key])
        print('All native and intervention snapshots exactly match.')
