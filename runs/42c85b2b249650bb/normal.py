"""AVX-512 fill using PCG64's public ctypes API and NumPy's own slow branch."""
import ctypes
from pathlib import Path
import time
import numpy as np

from az.native import INT,F32,I32,kernel
from paths import BASE,ROOT,stats,sha


class Normal:
    def __init__(self,key):
        self.gen = np.random.PCG64(key)
        self.source = self.gen.ctypes.bit_generator
        self.stream = np.zeros(8193,np.int32)
        self.stream[0] = 8192
        lib = Path(np.__file__).parent/"random/lib/libnpyrandom.a"
        self.fill = kernel(ROOT/"normal.cpp","normals",(ctypes.c_void_p,I32,INT,F32),
            "-march=native","-fno-strict-aliasing","-I"+np.get_include(),
            "-Wl,-u,random_standard_normal_f",str(lib),result=INT)

    def draw(self,x):
        if self.fill(self.source,self.stream,x.size,x):
            raise RuntimeError("rare branch exhausted reserved uniforms")


if __name__=="__main__":
    for key in (BASE+7600,BASE+7601):
        a,b = Normal(key),np.random.default_rng(key)
        for n in (1,17,4961,512*10*1024):
            x = np.empty(n,np.float32)
            a.draw(x)
            y = b.standard_normal(n,dtype=np.float32)
            assert np.array_equal(x.view(np.uint32),y.view(np.uint32))
        print(key,"agrees through",n+4979,sha(x),stats())
        x = np.empty((64,10,1024),np.float32)
        t = time.process_time()
        for _ in range(32):
            a.draw(x)
        fast = time.process_time()-t
        t = time.process_time()
        for _ in range(32):
            b.standard_normal(dtype=np.float32,out=x)
        print("2048 steps fast,stock",fast,time.process_time()-t,stats())
