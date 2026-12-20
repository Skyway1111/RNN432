"""GMP audit of n=4. Store integer numerators and the common binary exponent."""
from fractions import Fraction
import ctypes as ct
import sys
import time
import numpy as np
from panel import D,TMP,four,P4,solve
from study import arr
lib=ct.CDLL(str(TMP/'cert.so'))
lib.certify.argtypes=[ct.c_int,arr,ct.c_char_p]
lib.certify.restype=None

def cert(w):
    d=round((np.sqrt(25+4*w.size)-5)/2)
    assert w.size==d*(5+d) and d<=8
    out=ct.create_string_buffer(512)
    lib.certify(d,np.ascontiguousarray(w,float),out)
    lo,hi,bits,*counts=map(int,out.value.split())
    return Fraction(lo,1<<bits),Fraction(hi,1<<bits),out.value.decode(),counts

def check():
    for w in [np.zeros(36),np.ones(36),np.array([1.,0,0,0]+[0.]*16+[0.,0,0,0]+[1.,0,0,0]+[0.]*8),
              four(7,3)]:
        t=time.perf_counter()
        l,h,line,counts=cert(w)
        print('wall',time.perf_counter()-t,'bounds',float(l),float(h),'raw',line)
        if np.unique(w).size<3:assert l<=Fraction(1,4)<=h
        a=solve(w,4,P4,18)
        print('difference from ordinary K18',float((l+h)/2)-a[:,0].mean(),'counts',a[:,3:5].sum(0))
        assert abs(float((l+h)/2)-a[:,0].mean())<1e-11

def archive(d=4,start=0,end=16):
    d,start,end=map(int,(d,start,end))
    rows=[]
    if d==8:
        from higher import extra
    for b in range(start,end):
        t=time.perf_counter()
        for j in range(8 if d==4 else 5):
            w=four(b,j) if d==4 else extra(4,b,j)
            l,h,line,counts=cert(w)
            rows.append(f'{b} {j} {line}\n')
            dest=D/f'certificate{d}.txt'
            if not dest.is_file():
                (TMP/f'certificate{d}-{start}.txt').write_text(''.join(rows))
        print('GMP',d,b,'seconds',round(time.perf_counter()-t,3),'last interval',float(l),float(h))
    if dest.exists():assert rows==dest.read_text().splitlines(True)[start*(8 if d==4 else 5):end*(8 if d==4 else 5)]
    elif start==0 and end==(16 if d==4 else 4):dest.write_text(''.join(rows))

def summarize(d=4):
    d=int(d)
    lines=(D/f'certificate{d}.txt').read_text().splitlines()
    if d==4:
        a=np.load(D/'p4.npy')
        p=a[:,:,:,0].mean(-1)
        counts=a[:,:,:,3:5].sum(-2)
        v=np.load(D/'v4.npy')
        ref=v[:,:,:2].mean(-1)
        point=v[:,:,10]
    else:
        a=np.load(D/'plus4.npy').reshape(4,5,-1)
        p=a[:,:,0]
        counts=a[:,:,3:5]
        v=np.load(D/'external4.npy').reshape(4,5,-1)
        ref=v[:,:,2]
        point=v[:,:,0]
    widths=[];errors=[];higher=[];qmc=[];diff=[]
    assert len(lines)==p.size
    for ij,line in zip(np.ndindex(p.shape),lines):
        b,j,l,h,bits,leaves,wins,edges=map(int,line.split())
        assert (b,j)==ij
        lo,hi=Fraction(l,1<<bits),Fraction(h,1<<bits)
        assert 0<=lo<=hi<=1
        widths.append(float(hi-lo))
        errors.append(float(max(abs(lo-Fraction(p[ij])),abs(hi-Fraction(p[ij])))))
        higher.append(float(max(abs(lo-Fraction(ref[ij])),abs(hi-Fraction(ref[ij])))))
        qmc.append(float(max(Fraction(point[ij])-hi,lo-Fraction(point[ij]),0)))
        if tuple(counts[ij])!=(leaves,wins):diff.append([b,j,*counts[ij],leaves,wins])
    print('GMP four-input d',d,'copies',len(lines),'maximum width',max(widths))
    print('K12 max absolute upper, RMS upper, K18 max absolute upper',
          max(errors),np.sqrt(np.mean(np.square(errors))),max(higher))
    print('QMC RMS lower, upper MSE ratio',np.sqrt(np.mean(np.square(qmc))),np.mean(np.square(errors))/np.mean(np.square(qmc)))
    print('region counts differing',len(diff),diff[:12])

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
