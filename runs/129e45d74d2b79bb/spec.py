"""Reversal-memory design. The schedule and the Adam bias clock are independent."""
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE/'.cache'
FIRST, PILOT, TEST = 962000, 961980, 962100
BASE, SHADOW, SHORT = 65536, 8192, 4096
T = np.arange(2*BASE)
ARC = (.01*np.minimum(T/16384, 1)*np.maximum(.01**(2*T/2**20), .01)).astype('f')
EARLY, CONT = np.split(ARC, 2)
RATES = dict(E=EARLY, C=CONT, D=(CONT*(EARLY.sum(dtype=float)/CONT.sum(dtype=float))).astype('f'),
             W=EARLY[:SHORT][::-1].copy())
END = dict.fromkeys('AC AE AD FE IE NC'.split(), BASE)
END.update({a+s: SHADOW for s in 'CE' for a in 'MVB'})
END.update({a+s: SHORT for s in 'CE' for a in 'mvbZRU'})
END.update(dict.fromkeys('FC IC KC AW iE'.split(), SHORT))
STEPS = (1, 4, 16, 64, 256, 1024, 2048, SHORT, SHADOW, 16384, 32768, BASE)
KEYS = [(a,t) for a,end in END.items() for t in STEPS if t<=end]
INDEX = {k:j for j,k in enumerate(KEYS)}
SOURCES = 'T tm tv gm gv N nm nv I'.split()
NORMS = 'path raw sumsq last max max_abs max_rel delta m v peak'.split()


def initial(arm):
    a = arm[0]
    if a=='N':
        return 5,6,7,BASE
    if a in 'IiF':
        return (8 if a in 'Ii' else 0),None,None,0
    a = a.upper()
    return 0, (None if a in 'ZR' else 3 if a in 'MB' else 1), (None if a=='R' else 4 if a in 'VB' else 2), BASE


def digest(rows):
    h = sha256()
    for row in rows:
        h.update(np.ascontiguousarray(row))
    return h.hexdigest()
