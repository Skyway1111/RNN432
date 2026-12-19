"""Frozen cohort, treatment and assay definitions. All arrays ordered by start."""
from hashlib import sha256
from pathlib import Path
import numpy as np
from az import impulse, field

HERE = Path(__file__).resolve().parent
CACHE = HERE/'.cache'
FIRST, INPUT, DEV = 2160000, 2161000, 2177000
CUT, STOP, END = 8192, 65536, 1048576
GROUP, COUNT = 96, 192
EARLY = (0,128,256,512,1024,1536,2048,2560,3072,3584,4096,5120,6144,7168,CUT)
ACTIVE = (CUT+1,CUT+64,CUT+512,CUT+2048,12288,16384,20480,24576,32768,40960,49152,STOP)
RETURN = (STOP+64,STOP+512,STOP+2048,73728,81920,98304,131072,196608,262144,393216,524288,786432,END)
GRID = (*EARLY,*ACTIVE,*RETURN)
# J and K withhold one competing edge, D the diagonal. z controls receive matched noise.
ARMS = ('N','J','K','D','zJ','zK','zD','oJ','oK','oD','adj','far','pair','JK','lowJ','lowK')
LONG = ('J','K','D','zJ','zK','zD','adj','far')
STAGES = (4096,CUT,16384,32768,STOP,131072,262144,524288,END)
STEPS = np.arange(END,dtype=float)
LR = (.01*np.minimum(1,STEPS/16384)*np.maximum(.01,.01**(2*STEPS/END))).astype('f')


def digest(*items):
    h = sha256()
    for x in items:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def data(file):
    with np.load(file,allow_pickle=False) as z:
        return dict(z)


def unpack(w):
    return field.unpack(w.astype(float),16,10)


def forecast(w):
    """Only pulse responses enter. r is a second positive receiver for off-site controls."""
    a,r,_ = w
    gamma,u = impulse.pulse(w)
    loss = ((gamma-1)**2).mean(1)
    rank = np.argsort(np.where(a>0,loss,np.inf),kind='stable')
    c = rank[0] if a[rank[0]]>0 else loss.argmin()
    power = (u[1:]**2).mean(0)*r[c]**2
    power[c] = -1
    j,k = np.argsort(-power,kind='stable')[:2]
    free = ~np.isin(np.arange(16), [c,j,k])
    other = np.where(free & (a>0) if (free & (a>0)).any() else free,loss,np.inf).argmin()
    return np.array([c,j,k,other])


def sites(weights):
    return np.stack([forecast(unpack(w)) for w in weights])
