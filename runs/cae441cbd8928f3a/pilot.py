from common import *
import sys
from time import time

rows = []
for i in range(int(sys.argv[1])):
    seed = 5590000 + i
    state = start(seed)
    data = pool(seed)
    p,pr,pe,_,wf,cf=run(state,reps(),mode=1)
    t,r,e,_,wt,ct=run(state,data)
    times=t[:,1,1].astype(int)
    matches=times<=H
    good=times[matches]
    picks=select(p[:,1])
    pred=p[:,1,1].astype(int)
    effect=times[picks[1]]-times[picks[0]]
    x0=score(state[:1])[0,0]
    print(i,round(x0,4),len(good), min(good,default=0),max(good,default=0),
          'gap',np.ptp(good) if len(good) else 0, 'pred',pred[picks], 'actual',times[picks],
          'effect',effect,'slack %.2g'%t[:,1,5].min(), 'cost %.3f %.3f'%(cf,ct),flush=True)
    rows.append([len(good),np.ptp(good) if len(good) else 0, effect, times.mean()-times[picks[0]],
                 times[picks[1]]-times.mean(),np.mean(abs(times-pred)),len(np.unique(times)), np.mean(t[:,0,1]<=H)])
r=np.array(rows)
print('means',r.mean(0),'mixed',((r[:,0]>0)&(r[:,0]<720)).mean(),'delays',(r[:,1]>=128).mean())
