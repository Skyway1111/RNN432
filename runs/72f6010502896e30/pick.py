"""Stratification selected by agreement on separate unscored directions."""
import time
import closure
from study import *

def inputs():
    six=models(6,2400300).reshape(-1,432)
    eps=np.stack([rng(2400301,i).standard_normal(432) for i in range(32)])
    ordinary=starts()[:32,None]+SIGMA[None,:,None]*eps[:,None]
    return np.concatenate([six,ordinary.reshape(-1,432)])

def choose(pred):
    center=pred.mean(0)
    residual=(pred-center)**2
    def aggregate(sl):
        return residual[:,sl].mean(1)/np.mean((center*(1-center))[sl])
    loss=np.stack([aggregate(slice(i,i+12)) for i in range(0,72,12)]+[aggregate(slice(72,None))],1)
    score=.50*loss[:,:6].mean(1)+.15*loss[:,:6].max(1)+.35*loss[:,6]
    return score,loss

def root(k):
    return 2401000+512*k

def count(k):
    return 512 if k<4 else 128 if k<6 else 64

def mode(k):
    return 12 if k<2 else 4

def pick(k,mini):
    wires=inputs()
    seed=root(k)+np.arange(4 if mini else count(k))
    t=time.process_time()
    out=[]
    for j,s in enumerate(seed):
        g=closure.native(k,int(s),mode(k))
        out.append([closure.solve(w,g,int(CAPS[k]))[0] for w in wires])
        if (j+1)%32==0 and k>=6:print(k,j+1,round(time.process_time()-t,1),flush=True)
    pred=np.asarray(out)
    score,loss=choose(pred)
    best=int(np.argmin(score))
    print('level',k,'seed',seed[best],'ratio to avg',round(score[best]/score.mean(),3),'cost',round(time.process_time()-t,2),
          'risks',np.round(loss[best]*(CAPS[k]//2880),3),flush=True)
    if not mini:save(OUT/f'pick{k}.npz',pred=pred,score=score,loss=loss,seed=seed,sha=sha(wires))

if __name__=='__main__':
    import sys
    for k in map(int,sys.argv[2:]):
        pick(k,sys.argv[1]=='mini')
