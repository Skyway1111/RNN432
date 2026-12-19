"""Forecast each fork before opening live batches."""
import sys,time
from study import *

ARM_NAMES=['L','smooth1','smooth.25','full','cap','pair','first']
CHOICES=['L','full','drift','one','plug']

def forecast(g,i,cal=2048,test=4096):
    d,n=sz(g)
    w=raw(g)[0][i,0].astype(float)
    steps,grad0,bank=prior(g,i)
    moves,resid=directions(g,i,steps[0],grad0)
    p=Prefix(w,draw(g,i,2,cal),d)
    lm=[p.linear(m) for m in moves]
    models=[p.base,p.base,*lm,*[variant(m,3) for m in lm],*[variant(m,5) for m in lm]]
    scores,_=p.sweep(models)
    gain=scores[1:,:,0].mean(1).reshape(3,16)
    soft=np.array([[p.soft(m,T=T)[:,0].mean() for m in lm] for T in (1.,.25)])
    exact=p.sweep([p.full(m)[0] for m in moves],True)[0].mean(1)
    pred=np.stack([gain[0],*soft,exact,gain[1],gain[2]]).reshape(-1,8,2)
    fx=pred[:,:,0]-pred[:,:,1]
    idx=np.abs(fx).argmax(axis=1)
    signs=np.where(fx[np.arange(len(idx)),idx]<0,-1,1)
    selected=np.c_[np.r_[idx,0],np.r_[signs,1]]
    # Lock numerical predictions on test prefixes too, independent of training draws.
    p=Prefix(w,draw(g,i,3,test),d)
    estimate=[p.linear(steps[0]),p.full(steps[0])[0],*[p.linear(steps[k]) for k in (2,3,1)]]
    metrics=p.sweep([p.base,p.base,*estimate])[0][1:]
    sm=np.stack([p.soft(estimate[0],T=T)-p.soft(p.base,T=T) for T in (1.,.25)])
    return dict(steps=steps,gradient=grad0,bank=bank,
                selection=selected,contrast=fx,matches=resid,summary=metrics.mean(1),
                softmean=sm.mean(1),lock=np.array(digest(metrics,sm)))

def run(g,count,out,cal,test):
    now=time.monotonic()
    records=[]
    for i in range(count):
        rec=forecast(g,i,cal,test)
        records.append(rec)
        if i==0 or (i+1)%16==0: print('locked',g,i+1,'elapsed',round(time.monotonic()-now,3))
    save(out,**{k:np.stack([z[k] for z in records]) for k in rec},
         config=np.array([g,count,cal,test]),ids=raw(g)[1][:count])

if __name__=='__main__':
    g,count,cal,test=map(int,sys.argv[1:5])
    run(g,count,HOME/f'forecast{g}.npz' if g<4 else TMP/f'forecast{g}.npz',cal,test)
