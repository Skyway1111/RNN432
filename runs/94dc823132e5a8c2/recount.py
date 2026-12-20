"""Independent checks on the surprising +2 reversal and its first-moment control."""
import sys
from time import process_time
from common import *

def check(n):
    from verify import inequalities,direct
    d=load(HOME/'live_main.npz')
    c=load(HOME/'carry_live.npz')
    rows=[]
    tic=process_time()
    for i in range(n):
        offsets=[list(d['taps']).index(j) for j in (1,2)]
        x=stream(i,32768,4).standard_normal((4096,9))
        w=d['weights'][i,offsets,:2].reshape(-1,432)
        est=np.stack([inequalities(z,x) for z in w])
        saved=d['trajectory'][i,offsets,:2,:3].reshape(-1,3)
        err=abs(est-saved).max(0)
        assert max(err)<1.e-9
        np.testing.assert_array_equal(np.sign(est[::2]-est[1::2]),np.sign(saved[::2]-saved[1::2]))
        ww=c['secondw'][i].reshape(-1,432)
        xt=stream(i,32768,28).standard_normal((16384,10))
        count=direct(ww,xt)
        rows.append(np.r_[err,(count[::2]-count[1::2]).ravel()])
        if (i+1)%40==0: print('recount',i+1,'CPU',round(process_time()-tic,2))
    print('max abs',np.max(rows,axis=0)[:3])
    if n==len(d['ids']): store(HOME/'recount.npz',rows=np.stack(rows))

def report():
    from report import Stats
    data=load(HOME/'recount.npz')['rows']
    print('\nIndependent half-spaces all +1/+2 main GA max G A B errors, sign mismatches 0',data[:,:3].max(0))
    s=Stats(len(data),5499081)
    print('Direct iid 16384 full histories per learner j28, new +2 suffix, G A B')
    for lab,z in [('ordinary',data[:,3:6]),('m equal',data[:,6:]),('m minus ordinary',data[:,6:]-data[:,3:6])]:
        print(lab,*[s.mean(a) for a in z.T])

if __name__=='__main__':
    if sys.argv[1]=='report': report()
    else: check(int(sys.argv[1]))
