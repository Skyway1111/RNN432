"""Record the platform used by the archived native training run."""
import os
import platform
import subprocess
import sys
from pathlib import Path
import numpy, scipy, torch
print(platform.platform())
print(next(t for t in Path('/proc/cpuinfo').read_text().splitlines() if t.startswith("model name")))
print("Python",sys.version)
print("NumPy",numpy.__version__,"SciPy",scipy.__version__,"Torch",torch.__version__)
print(subprocess.check_output(["g++","--version"],text=True).splitlines()[0])
print("CUDA_VISIBLE_DEVICES",repr(os.getenv("CUDA_VISIBLE_DEVICES")),"OMP_NUM_THREADS",os.getenv("OMP_NUM_THREADS"),
      "OPENBLAS_NUM_THREADS",os.getenv("OPENBLAS_NUM_THREADS"))
