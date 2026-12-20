"""Recreate the crossed orders independently on two starts. Ignore the saved learner state."""
from pathlib import Path
import json
import numpy as np
from time import process_time
from az import learner
from independent import q64
from common import cache,root,digest,hits

def orders(x,i):
    a=x[10240:14336]
    b=x[19456:23552]
    # Independent flat bit addressing. Never call live.scenarios, exchange, or unpack.
    def read(tag):
        bits=np.load(cache/f'mask-o{tag}.npy').ravel()
        j=np.arange(4096*1024,dtype='i4')
        return ((bits[j//8]>>(7-j%8)) & 1).astype(bool).reshape(4096,1024)
    own=read(i)
    other=read(1-i)
    ta=np.arange(0,4096*1024,997)
    t,j=divmod(ta,1024)
    rows=np.vstack([a[t,:,j],b[t,:,j]]).astype('d')
    ref=np.mean([q64(w,rows) for w in np.load(cache/'refw.npy')],axis=0)
    mine=np.mean([q64(w,rows) for w in np.load(cache/f'vf{i}.npy')],axis=0)
    gap=np.diff((mine-ref).reshape(2,-1),axis=0).ravel()
    bad=(gap>0)!=own[t,j]
    print('i',i,'independent double score swaps checked',len(ta),'disagreements',bad.sum(),
          'max abs gap if any',abs(gap[bad]).max(initial=0))
    assert abs(gap[bad]).max(initial=0)<2e-5
    return [own,~own,other,~other]

def gather(x,swap):
    # Alternate permutation implementation using an explicit per-row gather.
    for t in range(0,24576,512):
        if 10240<=t<14336 or 19456<=t<23552:
            u=t-(10240 if t<14336 else 19456)
            s=swap[u:u+512]
            dst=np.arange(t,t+512)[:,None]
            j=np.arange(1024)[None,:]
            unshuffled=dst+np.where(s,9216 if t<14336 else -9216,0)
            yield t,np.ascontiguousarray(x[unshuffled,:,j].transpose(0,2,1))
        else:
            yield t,x[t:t+512]

def verify():
    manifest=json.loads((root/'seal.json').read_text())
    z=np.load(root/'raw.npz')
    def data(seed,n):
        return np.random.Generator(np.random.PCG64(seed)).standard_normal((n,10,1024),dtype=np.float32)
    x=data(5602000,24576)
    panels=[data(s,32) for s in (5603000,5603001)]
    for i in (0,1):
        start=learner.initial(5600000+i)
        assert digest(start)==manifest[str(i)]['w0']
        expected=z['main_hits'][i]
        finals=z['main_end'][i]
        for j,swap in enumerate(orders(x,i)):
            s=start.copy()
            counts=[]
            for t,y in gather(x,swap):
                learner.advance(s,t,y)
                counts.append([hits(s,p) for p in panels])
                if t+512==10240:
                    assert digest(s)==manifest[str(i)]['upper_prefix']
            assert digest(s)==finals[j]
            np.testing.assert_array_equal(counts,expected[j])
            print(i,z['main_arms'][j],'digest',digest(s),'both panels all ages exact')
    print('CPU',process_time())
if __name__=='__main__': verify()
