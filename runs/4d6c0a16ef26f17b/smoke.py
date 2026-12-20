"""Cheap private checks with disjoint synthetic weights."""
import sys
from time import process_time
import numpy as np
from design import forecast, digest, unpack, drives, threshold, pulse

g = np.random.default_rng(5649100)
w = g.normal(size=432)*.19
w[:16] += np.copysign(.035,w[:16])
x = g.normal(size=(int(sys.argv[1]),10))
a,r,o = unpack(w)
def check(w,x):
    z = forecast(w,900,x)
    y,s,e,f,ids,q = z
    print('synthetic',x.shape,digest(z),s[0,:4])
    b,d = drives(w,x)
    actual = ((d+a*x[:,-1:]).clip(min=0)@o.T).argmax(1)
    assert not np.any((e!=actual[:,None]) & (f==0))
    assert np.all((s[:,1:-3:4]>=-1e-8) & (s[:,1:-3:4]<=s[:,0:-3:4]+1e-8))
    assert np.all(s[:,1+12*4]<=s[:,1+10*4]+1e-8)
    assert np.all(s[:,1+10*4]<=s[:,1+9*4]+1e-8)
    u,v=threshold(w,d)[0]
    np.testing.assert_allclose(u+v,2*d,atol=1e-13)
    np.testing.assert_allclose(-u[:,pulse(w)[0]]/a[pulse(w)[0]], -d[np.arange(len(q)),q]/a[q],atol=1e-14)
    return z

z = check(w,x)
t = process_time()
z2 = check(w,x)
assert digest(z2)==digest(z)
print('CPU warm',process_time()-t)

from validate import intervals
b,d = drives(w,x)
for i,t,y in ((8,b,z[2][:,2]),(9,d,z[0][0,:,0])):
    st=process_time()
    audit = intervals(w,x,t,i)
    print('synthetic intervals',i,np.round(audit.mean(0),6),'CPU',process_time()-st)
    np.testing.assert_array_equal(audit[:,11],y)
    np.testing.assert_array_equal(audit[:,12],((d+a*x[:,-1:]).clip(min=0)@o.T).argmax(1))
    if i==8:
        np.testing.assert_array_equal(audit[:,13],z[3][:,2])
    else:
        np.testing.assert_allclose(audit[:,1].sum(),z[1][0,1],atol=1e-10)
