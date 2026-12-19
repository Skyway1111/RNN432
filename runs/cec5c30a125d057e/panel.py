"""Paired FP64 tests on ordinary Gaussian sequences."""
from concurrent.futures import ThreadPoolExecutor
from time import process_time
import sys

import numpy as np
from scipy.special import ndtr,logsumexp

from az.impulse import pulse
from model import HERE,RNG,parts
from trial import AGES,collect,digest

KEYS=('hit ce H C L lastH lastL pickMax pickThird confidence role Q absQ Tmse '
      'bias lastQ missed false hit1 hit2 hit3 hit4 hit5 hit6 hit7 hit8 hit9 hit10 '
      'aj inRest veto gain otherOut outNorm row col otherR self incoming outgoing src '
      'contact pulseRMS fromSrc').split()


class Panel:
    def __init__(self,x):
        self.x=x
        self.max,self.y,self.third=x.argsort(axis=1,kind='stable')[:,-1:-4:-1].T
        self.labs=np.eye(10)[self.y]
        self.H=self.max==9
        self.C=self.y==9
        self.L=~(self.H|self.C)
        self.history=np.zeros_like(x.T)
        self.history[1:]=np.maximum.accumulate(x[:,:-1].T.clip(0),axis=0)
        self.prob=ndtr(self.history)
        self.count=self.labs.sum(0)

    def inspect(self,w,j,src):
        a,r,o=parts(w.astype(float))
        h=np.zeros((len(self.y),16))
        se=np.zeros(16)
        threshold=np.empty_like(self.history)
        for t,(u,m) in enumerate(zip(self.x.T,self.history)):
            z=h@r.T
            y=z+m[:,None]*a
            se+=np.einsum('ij,ij->j',y,y)
            threshold[t]=-z[:,j]/(a[j] if a[j] else 1)
            h=(z+u[:,None]*a).clip(0)
        se=np.divide(se,a*a*10*len(self.y),out=np.full_like(se,np.inf),where=a!=0)
        gap=ndtr(threshold)-self.prob
        logits=h@o.T
        win=logits.argmax(1)
        hit=win==self.y
        lse=logsumexp(logits,axis=1)
        ce=lse-logits[np.arange(len(win)),self.y]
        conf=np.exp(logits.max(1)-lse)
        nxt=(hit.mean(),ce.mean(),hit[self.H].mean(),hit[self.C].mean(),hit[self.L].mean(),
             (win[self.H]==9).mean(),(win[self.L]==9).mean(),(win==self.max).mean(),
             (win==self.third).mean(),conf.mean(),se.argmin(),gap.mean(),abs(gap).mean(),se[j],
             (threshold-self.history).mean(),gap[-1].mean(),gap.clip(0).mean(),(-gap).clip(0).mean(),
             *((hit@self.labs)/self.count),*connections(w,j,src))
        assert len(nxt)==len(KEYS)
        return np.array(nxt),win


def connections(w,j,src):
    a,r,o=parts(w.astype(float))
    gamma,states=pulse((a,r,o))
    strength=r[j]*np.sqrt(np.mean(states[1:]**2,axis=0))
    idx=np.arange(16)!=j
    norm=np.linalg.norm
    o=o-o.mean(0)
    A=abs(a[j])
    X=norm(a[idx])
    return (a[j],X,-o[9,j],-o[9,j]*A,norm(o[:,idx]),norm(o),norm(r[j,idx]),norm(r[idx,j]),
            norm(r[idx][:,idx]),-r[j,j],norm(r[j,idx])*X/A,norm(r[idx,j])*A/X,
            abs(strength).argmax(),r[j,src],norm(gamma[j]-1)/3,-strength[src]/a[j])


def case(i,age,w,j,before,n=4096,root=2452000):
    x=RNG([root+i,age]).normal(size=(n,10))
    panel=Panel(x)
    src=connections(before[0],j,0)[12]
    z=[]
    for a in (before[0],*w):
        data,_=panel.inspect(a,j,src)
        z.append(data)
    return np.stack(z)


def assess(data,age,offset=0,n=4096,root=2452000):
    def score(i):
        return case(i+offset,age,data['w'][i],data['j'][i],data['before'][i,0],n,root)
    with ThreadPoolExecutor(2) as pool:
        return np.stack(list(pool.map(score,range(len(data['w'])))))


def full(a):
    with np.load(HERE/f'{a}.npz') as f:
        return {k:f[k] for k in f.files}


def assess_all(check=False):
    tic=process_time()
    result={}
    for age in AGES:
        z=assess(full(f'raw{age}'),age)
        assert np.isfinite(z).all()
        print('assessed',age,z.shape,round(process_time()-tic,2),flush=True)
        result[str(age)]=z
    if check:
        assert digest(result)==digest(full('panels'))
    else:
        np.savez(HERE/'panels.npz',**result)
    print('primary panel',digest(result))


if __name__=='__main__': assess_all('check' in sys.argv)
