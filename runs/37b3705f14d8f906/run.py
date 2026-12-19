"""Acquisition stages. No treated training runs before the forecast locks."""
import sys
from time import process_time

from start import prefix
from base import digest, read, seed, stamp, write
import compete
import order
import predict
import routes
import score
import trial

N = 112
STAGES = {
    "init": ("start",),
    "prior": ("prior","routes"),
    "matched": ("matched2_","matched3_","fit"),
    "test": ("trial2_","trial3_"),
    "readout": ("score2_","score3_","order","compete"),
}


def acquire(stage,i):
    if stage=="init":
        early = {}
        final = prefix(seed(i,0),seed(i,1),early=early)
        write("start",i,state=final,**early)
    elif stage=="prior":
        predict.prior(i)
        routes.prior(i,True)
    elif stage=="matched":
        for stream in (2,3):
            predict.matched(i,stream)
        order.fit(i)
    elif stage=="test":
        for stream in (2,3):
            trial.trial(i,stream)
    elif stage=="readout":
        for stream in (2,3):
            score.evaluate(i,stream)
        order.study(i)
        compete.evaluate(i,True)
    else:
        raise ValueError(stage)


def replay(i):
    for stage,keys in STAGES.items():
        before = {k:digest(read(k,i)) for k in keys}
        acquire(stage,i)
        after = {k:digest(read(k,i)) for k in keys}
        if before!=after:
            raise AssertionError((stage,i,before,after))
        print("replayed",i,stage,len(after))


if __name__=="__main__":
    stage = sys.argv[1]
    if stage=="lock":
        for s in sys.argv[2:]:
            for key in STAGES[s]:
                stamp(key,N)
    else:
        for i in map(int,sys.argv[2:]):
            t = process_time()
            if stage=="all":
                for s in STAGES:
                    acquire(s,i)
            elif stage=="replay":
                replay(i)
            else:
                acquire(stage,i)
            print("complete",stage,i,f"{process_time()-t:.4f}")
