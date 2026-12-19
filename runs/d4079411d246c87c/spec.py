"""Frozen design for reversal-teaching."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / '.cache'
FIRST, LIMIT, PILOT = 813000, 813064, 812980
TEST, BOOT = 813100, 813104
SWITCH, STOP = 65536, 131072
ARMS = ('N', 'T', 'C', 'K')
TIMES = np.r_[0, 1024, 2048, np.arange(4096, SWITCH + 1, 4096),
              SWITCH + 2**np.arange(0, 17)]
PIVOTS = np.array([4096, 8192, 16384, 32768, SWITCH, SWITCH + 256, SWITCH + 4096, STOP])
SPLIT = np.searchsorted(TIMES, SWITCH)
