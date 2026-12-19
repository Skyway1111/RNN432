"""Check archived evidence against the regenerated local weights and replay exact witnesses."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import re

import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE/'.cache'
ARCHIVE=dict((int(k),s) for k,s in re.findall(
    r'^\[raw (\d+)\]\n(.*?)(?=^\[raw |\Z)', (HERE/'result.txt').read_text(),re.M|re.S))
BITS=np.array(list(product((0,1),repeat=3)))
CHI=(2*BITS-1).prod(1)


def lines(i,prefix):
    return [x for x in ARCHIVE[i].splitlines() if x.startswith(prefix)]


def digest(a):
    return sha256(a.tobytes()).hexdigest()[:20]


def snapshots():
    seen=set()
    for j in (100,101,102,103,104,107):
        for row in lines(j,'train '):
            _,seed,stream,arm,age,h,g,*_=row.split()
            i=int(seed)-1920000
            key=arm+age
            assert int(stream)==1921000+i and (i,key) not in seen
            seen.add((i,key))
            with np.load(DATA/f'start{i}.npz') as f:
                p=f[key]
            assert digest(p[0])==h and digest(p[1:])==g
    expected=set()
    for i in range(48):
        expected.add((i,'N1024'))
        for age in (2048,3072,4096,6144,8192):
            if age>4096 and i>=24:
                continue
            for arm in (('N','D9','D10') if age>4096 else ('N','D9','D10','L9','V9','L10','R')):
                expected.add((i,arm+str(age)))
    assert seen==expected
    print('matched snapshots',len(seen),'including optimizer moments')
    for row in lines(110,'fit '):
        _,i,age,k,*v=row.split()
        with np.load(DATA/f'fit_{i}_{age}.npz') as f:
            assert digest(f[k])==v[int(k=='P')]
    assert len(lines(110,'fit '))==256
    print('matched P/T/W/C fits',256)
    for j,prefix in ((110,'match '),(124,'challenge match ')):
        for row in lines(j,prefix):
            assert row.split()[-1]==row.split()[-2]
        print('matched calibration masses',j,len(lines(j,prefix)))
    for name in ('continuation ','force ','ci ','correlation ','force.coherent'):
        assert lines(122,name)==lines(126,name)
    print('matched dose checkpoint records',len(lines(126,'continuation ')))


def replay(i,age,t,record,sites):
    def read(key,n):
        start=record.index(key)+1
        return np.array(record[start:start+n],int)
    idx=np.r_[read('sites',2),t-1]
    x=np.tile(read('base',10),(8,1))
    x[:,idx]=np.where(BITS,read('other',3),x[0,idx])
    assert len(set(map(tuple,x)))==8
    assert np.all(np.diff(np.sort(x)[:,-3:],axis=1)>0)
    task=x.argsort(1)[:,-2]
    np.testing.assert_array_equal(task,read('task',8))
    with np.load(DATA/f'start{i}.npz') as f:
        p=f['N'+str(age)][0]
    den=max(float(v).as_integer_ratio()[1] for v in p)
    p=np.array([int(v*den) for v in p],dtype=object)
    a,r,o=p[:16],p[16:272].reshape(16,16),p[272:].reshape(10,16)
    h=np.zeros((16,8),dtype=object)
    for j in range(9):
        h=np.maximum(0,r@h+np.outer(a,x[:,j])*den**j)
    last=np.outer(a,x[:,9])*den**9
    y=np.maximum(0,r@h+last)
    z=o@y
    assert (np.sort(z,axis=0)[-1]>np.sort(z,axis=0)[-2]).all()
    truth=z.argmax(0)
    np.testing.assert_array_equal(truth,read('choices',8))
    assert truth[0]!=truth[1] and np.all(truth==np.where(CHI>0,truth[1],truth[0]))
    # Each predicted column uses seven other columns. Recompute the four final
    # receivers from the opposite branch of the last input, even in integer arithmetic.
    complete=np.eye(8,dtype=int)-np.outer(CHI,CHI)
    pair=(z@complete).argmax(0)
    np.testing.assert_array_equal(pair,read('pair',8))
    assert np.all(pair!=truth)
    if t==9:
        held=np.maximum(0,r@(h@complete)+last)
    else:
        selected=sites[i,age]
        held=y@complete
        held[selected]=np.maximum(0,r[selected]@h[:,np.arange(8)^1]+last[selected])
    predictions=(o@held).argmax(0)
    np.testing.assert_array_equal(predictions,read('gates',8))
    return bool((task==task[0]).all() and (truth!=task).all()),bool((predictions==truth).all())


def witnesses():
    sites={}
    for row in lines(112,'sites '):
        _,i,age,t,*_=row.split()
        if t=='10':
            sites[int(i),int(age)]=list(map(int,re.search(r'exc=\[(.*?)\]',row)[1].split(',')))
    assert len(sites)==96
    for age in (1024,4096):
        found,perfect=set(),set()
        for t in (9,10):
            rows=[r.split() for r in lines(116,'witness ') if r.split()[2:4]==[str(age),str(t)]]
            for row in rows:
                i=int(row[1])
                ok,yes=replay(i,age,t,row,sites)
                if ok:
                    found.add(i)
                    if yes:
                        perfect.add(i)
            print('integer replays',age,t,len(rows),'pair completions missed',8*len(rows))
        print('distinct constant and all wrong',age,len(found),'perfect among these',len(perfect))
        print('IDs',sorted(found),sorted(perfect))
    assert len(lines(116,'search '))==128


if __name__=='__main__':
    snapshots()
    witnesses()
