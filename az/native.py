"""Load a local C++ kernel once, without leaving build products in the checkout."""
import ctypes
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

F32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
F64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
I32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
INT = ctypes.c_int


@cache
def kernel(source, symbol, arguments, *flags, result=None):
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp)/"kernel.so"
        subprocess.run(["g++", "-std=c++17", "-O3", *flags, "-fPIC", "-shared",
                        Path(source).with_suffix(".cpp"), "-o", lib], check=True)
        fn = getattr(ctypes.CDLL(str(lib)), symbol)
        fn.argtypes = arguments
        fn.restype = result
        return fn
