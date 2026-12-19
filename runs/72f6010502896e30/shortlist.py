"""Repeat the small design choice on broader unscored directions, using a separate center."""
import time
import closure
from study import *
from pick import mode

def check_set():
    six=models(32,2400310).reshape(-1,432)
    eps=np.stack([rng(2400311,i).standard_normal(432) for i in range(64)])
    ordinary=starts()[64:128,None]+SIGMA[None,:,None]*eps[:,None]
    return np.concatenate([six,ordinary.reshape(-1,432)])

def decide(answers,other):
    central=answers[:other].mean(axis=0)
    residual=(answers[other:]-central)**2
    def ratios(n,m):
        p=central[n:].reshape(-1,m,2)
        return (residual[:,n:].reshape(len(residual),-1,m,2).mean(2)/(p*(1-p)).mean(1))
    p=central[:384].reshape(6,32,2)
    primary=residual[:,:384].reshape(len(residual),6,32,2).mean(2)/(p*(1-p)).mean(1)
    secondary=ratios(384,64)[:,0]
    cost=.6*primary.mean((1,2))+.10*primary.max((1,2))+.3*secondary.mean(1)
    return cost,primary,secondary

def select(k,test=False):
    start=time.process_time()
    wires=check_set()
    old=load(OUT/f'pick{k}.npz')
    keep=old['seed'][np.argsort(old['score'])[:64]]
    c=96
    candidate=np.r_[2406000+k*100+np.arange(c),keep]
    if test:
        candidate=candidate[[0,1,2,3,96,97,98,99]]
        c=4
    pred=np.empty((len(candidate),len(wires)))
    for j,seed in enumerate(candidate):
        g=closure.native(k,int(seed),mode(k))
        pred[j]=[closure.solve(w,g,int(CAPS[k]))[0] for w in wires]
    scores,a,b=decide(pred,c)
    win=scores.argmin()
    print('k',k,'root',candidate[c+win],'vs initial',round(scores[win]/scores[0],3),'risk',
          np.round(np.r_[a[win].mean(0),b[win]]*(CAPS[k]//2880),3),'initial',np.round(np.r_[a[0].mean(0),b[0]]*(CAPS[k]//2880),3),round(time.process_time()-start,2),flush=True)
    if not test:save(OUT/f'short{k}.npz',pred=pred,sha=sha(wires),scores=scores,candidate=candidate,center_count=c)
if __name__=='__main__':
    import sys
    for k in map(int,sys.argv[2:]):
        select(k,sys.argv[1]=='mini')
