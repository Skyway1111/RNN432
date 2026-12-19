"""Assignment, positions (1-based labels), arms, snapshots and seeds."""
from pathlib import Path
from hashlib import sha256

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / '.cache'
FIRST, TEST, BOOT, DEV = 2000000, 2015000, 2016000, 2017000
CUT, STOP, END = 8192, 32768, 65536
LR = (.01*np.minimum(np.arange(END)/16384,1)*np.maximum(.01**(2*np.arange(END)/2**20),.01)).astype('f')
PRE = (2048,4096,CUT)
ACTIVE = (CUT+1,CUT+64,CUT+512,CUT+2048,12288,16384,24576,STOP)
RETURN = (STOP+64,STOP+512,STOP+4096,49152,END)

# Each arm specifies projected position, label mask, gradient term to delete (+) or restore (−).
SPEC = {'N':(9,0,0), **{f'P{i}':(i,1,0) for i in range(1,9)},'C':(9,1,0),'T':(10,1,0),
        'A':(9,2,0),'B':(9,3,0),'D':(9,4,0),'AB':(9,5,0),'Pair8':(9,6,0),
        'C+A':(9,7,0),'C+B':(9,8,0),'A8':(9,9,0),'B8':(9,10,0),
        'U':(9,0,1),'V':(9,2,-1),'sign':(9,0,0),'other':(9,0,0),
        'dB':(9,0,2),'B+dB':(9,3,-2),'dC':(9,0,3),'C+dC':(9,1,-3),'C+dA':(9,1,-1),
        'dH':(9,0,4),'dL':(9,0,5),'veto':(9,0,6),'read':(9,0,7),
        'row':(9,0,8),'col':(9,0,9),'early':(9,0,10),'t9':(9,0,11),'self':(9,0,12),
        'CEh':(9,0,13),'CEs':(9,0,14),'CEr':(9,0,15),'CE9':(9,0,16),
        'CEsign':(9,0,0),'CEother':(9,0,0),
        'AH':(9,11,0),'AL':(9,12,0),'C+H':(9,13,0),'C+dH':(9,1,-4),
        'AB+dA':(9,5,-1),'dAB':(9,0,17),'dD':(9,0,18),'A+self':(9,2,-12),
        'A+read':(9,2,-7),'A+row':(9,2,-8),'A+col':(9,2,-9),'A+early':(9,2,-10)}
ARMS = tuple(SPEC)
LATE = tuple('N C T A B U V sign other C+dA C+A CEh CEs'.split())
REPEAT = tuple('N A B U V sign other CEh CEs C T C+dA'.split())


def digest(*xs):
    h = sha256()
    for x in xs:
        h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def unpack(w):
    a = np.asarray(w, float)
    assert a.shape == (432,) and np.isfinite(a).all()
    return a[:16],a[16:272].reshape(16,16),a[272:].reshape(10,16)


def cond(w, x, trace=False):
    a,r,o = unpack(w)
    h = np.zeros((len(x),16))
    z = []
    for col in x.T:
        h = (h@r.T + col[:,None]*a).clip(min=0)
        if trace:
            z.append(h)
    return np.stack(z,1) if trace else h


def select(w,x):
    a,r,o = unpack(w)
    inc = np.diff(np.maximum.accumulate(np.pad(x,((0,0),(1,0))),axis=1),axis=1)
    mse = np.mean((cond(w,x,True)/np.where(a>0,a,1)-inc[:,:,None])**2,axis=(0,1))
    order = np.argsort(np.where(a>0,mse,np.inf),kind='stable')
    return order[:2]
