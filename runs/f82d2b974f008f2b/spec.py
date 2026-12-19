import os
from hashlib import sha256
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE/'.cache'
BASE = 5130000
DEV = BASE+8000
B = 1024
GROUP = 64
COUNT = 192
AGES = (2048,8192,32768)
GRID = (8,32,128,512,2048,4096,8192)
# E/F train one matrix against the other on the native path. C combines these at readout.
ARMS = ('N','U','M','H','D','A','B','G','L','J','E','F','V')
PREDS = ('N','P','Q','Z','T','V')
STATS = ('sum','instant','lag1','lag4','lag16','forward','backward','crosshalf')
NS = {16:3 if os.environ.get('SHORT')=='1' else 10,4:3}

def tag(d):
    return f'{d}x{NS[d]}'


def dimensions(d):
    return d, d*d, NS[d]*d, d*d


def digest(*xs):
    h = sha256()
    for x in xs:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def source(d,offset,phase):
    # phase 0 is prefix, 1..3 are suffix draws. Same row across arms only.
    if d==16 and NS[d]==3:
        return BASE+3000+phase*64+offset//GROUP
    return BASE+1000+(0 if d==16 else 1000)+phase*200+offset//GROUP


def initseed(d):
    return BASE+(0 if d==16 else 500)


def schedule(d):
    t = np.arange(65536,dtype=float)
    lr = .04/np.sqrt(d)*np.minimum(1.,t/16384)*np.maximum(.01,.01**(2*t/2**20))
    return np.stack((lr,1-lr*.001,lr/(1-.9**(t+1)),1/np.sqrt(1-.999**(t+1))),1).astype('f')


def unpack(w,d):
    a,e,o,f = np.split(w,np.cumsum(dimensions(d))[:-1],axis=-1)
    return a,e.reshape(*e.shape[:-1],d,d),o.reshape(*o.shape[:-1],NS[d],d),f.reshape(*f.shape[:-1],d,d)


def data(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def save(path,**arrays):
    for k,v in arrays.items():
        assert np.isfinite(v).all(), (path,k)
    if path.exists():
        old = data(path)
        assert old.keys()==arrays.keys()
        for k,v in arrays.items():
            np.testing.assert_array_equal(v,old[k],err_msg=k)
        action = 'replay'
    else:
        tmp = path.with_suffix('.partial.npz')
        np.savez(tmp,**arrays)
        tmp.rename(path)
        action = 'save'
    print(action,path.name,digest(*arrays.values()))
