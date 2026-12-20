"""Fresh continuation check for a high-leverage +32 pair contrast."""
import sys

import numpy as np
import experiment as job
from cross import T, FUTURES, PANELS
from common import HOME, load, store, stream
from hardscore import scores
from metrics import contrasts, sample
from blocks import collect

TAPS = (8,32)

def redraw(i,p,j):
    after = p['after'][i]
    seq = job.draw(i,T,FUTURES[j],32,1024)
    one,_,g,_,_ = job.response(job.release(job.row(p,i)),T,seq)
    fork = job.intervene(one,g,T,False)[[0,4]].reshape(4,3,432)
    for k,x in enumerate(seq[:2],1):
        after = job.advance(after,job.grads(after,x),T+k)
    states = np.concatenate((fork,after[None]))
    w = []
    for k,x in enumerate(seq[2:],3):
        states = job.advance(states,job.grads(states,x),T+k)
        if k in TAPS:
            w.append(states[:,0])
    panel = stream(i,T,PANELS[j]).standard_normal((job.TEST_ROWS,9))
    return scores(np.concatenate(w),panel)[0][:,:3].reshape(2,5,3)

def acquire(repeats, count):
    assert 1<=repeats<=3
    p,d = [load(HOME/f'{stage}_main.npz') for stage in ('prior','live')]
    for i in (0,125,159):
        z = redraw(i,p,0)
        for row,t in zip(z,TAPS):
            for a,label in enumerate(('both','ordinary')):
                idx = list(d['names']).index(f'{t}_{label}')
                np.testing.assert_array_equal(row[2*a:2*a+2],d['level'][i,idx,:,:3])
            np.testing.assert_array_equal(row[4],d['native'][i,job.TAPS.index(t)+3,:3])
    print('primary persistence replay including learner 5530125 passed')
    def one(i):
        return dict(level=np.stack([redraw(i,p,j) for j in range(1,1+repeats)]))
    out = collect(f'tail{repeats}',count,one)['level']
    path = HOME/'tail.npz'
    if count == len(d['ids']):
        store(path,ids=d['ids'],steps=TAPS,futures=FUTURES[1:1+repeats],panels=PANELS[1:1+repeats],level=out)
    elif path.exists():
        ref = load(path)
        np.testing.assert_array_equal(out,ref['level'][:count,:repeats])
        print('exact persistence replay',count)

def report(d,s):
    r=load(HOME/'tail.npz')
    np.testing.assert_array_equal(r['ids'],d['ids'])
    print('\nExploratory leverage and persistence. Original primary intervals unchanged. Fresh siblings',r['futures'],'panels',r['panels'])
    for j,t in enumerate(TAPS):
        x=r['level'][:,:,j]
        contrast=contrasts(x[:,:,:2])-contrasts(x[:,:,2:4])
        avg=x[:,:,:2].mean(2)-x[:,:,2:4].mean(2)
        native=x[:,:,:2].mean(2)-x[:,:,4]
        print('+',t,'paired contrast c0 minus ordinary, G A, each redraw')
        for z in contrast.transpose(1,0,2):
            print(' ',*[s.mean(v) for v in z[:,:2].T])
        print('  redraw means. G and A contrast, difference in arm averages, vs unedited native')
        for z in (contrast,avg,native):
            print('  ',*[s.mean(v) for v in z.mean(1)[:,:2].T])
        for k,label in enumerate('GA'):
            delta=sample(d,f'{t}_both',k)-sample(d,f'{t}_ordinary',k)
            i=np.argmax(abs(delta))
            print('  primary',label,'median, largest absolute case, removing that one for leverage only, same learner redraws',
                  np.median(delta),d['ids'][i],delta[i],np.delete(delta,i).mean(),contrast[i,:,k])
            print('  correlation across learners between main and redraw mean',np.corrcoef(delta,contrast.mean(1)[:,k])[0,1])
    i=d['proxy_error'].argmax()
    print('  largest K0 relative miss id, fraction, absolute G error',
          d['ids'][i],d['proxy_error'][i],abs(sample(d,'proxy')[i]-sample(d,'c0')[i]))

if __name__=='__main__':
    acquire(*map(int,sys.argv[1:3]))
