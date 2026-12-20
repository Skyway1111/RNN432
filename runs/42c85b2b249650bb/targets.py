"""Reuse one PCG64 draw buffer for ordinary full-batch trajectories."""
import sys
import time
import numpy as np
from az import learner
from paths import AGES,BASE,TMP,load,put,stats,sha
from normal import Normal


def train(w,key,ticks,chunk=64):
    rng = Normal(key)
    s = np.zeros((3,432),np.float32)
    s[0] = w
    out = []
    x = np.empty((chunk,10,1024),np.float32)
    for t in range(0,ticks,chunk):
        rng.draw(x)
        learner.advance(s,t,x)
        if t+chunk in AGES:
            out.append(s[0].copy())
    return np.stack(out)


def check():
    w = load("dev0")[0]
    out = load("dev1")[0]
    for chunk,ticks in ((64,1024),(64,32768)):
        t = time.process_time()
        y = train(w,BASE+1500,ticks,chunk)
        print(chunk,ticks,"steps",time.process_time()-t,"actual",sha(y),stats())
        assert np.array_equal(out[:len(y)],y)


def target(rep):
    w0 = load("test0")
    assert rep in (1,2) and len(w0)==96
    out = []
    t = time.process_time()
    for i,w in enumerate(w0):
        a = train(w,BASE+1000*rep+i,AGES[-1])
        out.append(a)
        if (i+1)%4==0 or i==0:
            np.savez(TMP/("partial"+str(rep)+".npz"),states=np.stack(out))
            print("sibling",rep,i+1,"per model CPU",(time.process_time()-t)/(i+1),stats())
    put("test"+str(rep),np.stack(out))


if __name__=="__main__":
    if sys.argv[1]=="check":
        check()
    else:
        target(int(sys.argv[1]))
