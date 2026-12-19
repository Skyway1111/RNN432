"""One global layout selected by unscored agreement, no references."""
import sys
from time import process_time
import numpy as np
from common import CACHE, panel, save
from line import CAPS, MULT, schedule, layout, solve

FIRST = 2341000


def choose(n, nseeds):
    w=panel(2340099)[:, :n].copy()
    values=np.empty((nseeds,len(CAPS),*w.shape[:-1]))
    start=process_time()
    for j in range(nseeds):
        for k,m in enumerate(MULT):
            g=layout(m,FIRST+j,k>=4)
            y,_,_=solve(w,g,schedule(k),CAPS[k])
            values[j,k]=y
        if (j+1)%16==0:
            print(j+1, 'layouts', round(process_time()-start,3),flush=True)
    mean=values.mean(0)
    v=(mean*(1-mean)).mean(2)
    loss=np.square(values-mean).mean(3)/v*(CAPS//2880)[:,None]
    score=loss.mean((1,2))+.35*loss.max((1,2))+.25*loss[:,5:].mean((1,2))
    best=score.argmin()
    print('best global assignment',FIRST+best,score[best], 'median',np.median(score))
    print('best and mean normalized disagreement\n',np.round(np.column_stack([loss[best],loss.mean(0)]),4))
    print('selection CPU', process_time()-start)
    save(CACHE/f'select-{n}-{nseeds}.npz',values=values,score=score,loss=loss)


if __name__=='__main__':
    choose(*map(int,sys.argv[1:]))
