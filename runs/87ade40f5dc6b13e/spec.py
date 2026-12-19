"""Common seeds, interventions and saved checkpoints."""
from hashlib import sha256
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / '.cache'
FIRST, LIMIT, PILOT = 828000, 80, 827980
TEST, BOOT, SOBOL = 828100, 828104, 828500
A = (10*.30863-1)/9
SCALE = {'K': A, 's': .125, 'b': .5}
FORK = dict(P=('K',4096,'N'), U=('K',16384,'N'),
            **{'N'+arm: ('N',2048,arm) for arm in 'KTLAB'})
STOP = dict.fromkeys('NKPU', 65536) | dict.fromkeys('TF', 32768) | {'W': 16384}
STOP |= dict.fromkeys('sbLMQABCD', 8192) | dict.fromkeys(list(FORK)[2:], 6144)
GRID = np.r_[1024:8193:1024, 10240:16385:2048, 20480:32769:4096]
KEY = (4096, 8192, 16384, 65536)
TIMES = np.r_[0, 128, 256, 512, GRID, 49152, 65536]
FORECAST = np.array([128, 256, 512, 1024, 2048, 4096])
t = np.arange(65536)
RATES = np.stack([.01*np.minimum(t/w, 1)*np.maximum(.01**(2*t/2**20), .01)
                  for w in (16384,4096)])


def dates(arm):
    return TIMES[TIMES <= STOP[arm]]


def digest(rows):
    h = sha256()
    for row in rows:
        h.update(np.ascontiguousarray(row))
    return h.hexdigest()
