"""Stock continuation of the same trajectories, carrying both moments and clock."""
from archive import *
from report import estimate

FOLLOW=['N','S','T','IAC','I','IA','IC','Hi','Lo']
DATES=np.array([40960,49152,65536])


def one(seed,work,reference):
    train=tiny._kernel()
    state=work.copy()
    data=rng(seed,4)
    release=np.zeros((len(state),2),np.int32)
    path=np.empty((CHUNK,len(state),10))
    saved=[]
    for t in range(END,DATES[-1],CHUNK):
        train(t,CHUNK,len(state),data.standard_normal((CHUNK,2,B)),state,path,release)
        if t+CHUNK in AFTER:
            np.testing.assert_array_equal(state[:,0],reference[np.flatnonzero(AFTER==t+CHUNK)[0]])
        if t+CHUNK in DATES:
            saved.append(state[:,0].copy())
    assert np.isfinite(state).all()
    return dict(seed=seed,w=np.stack(saved))


def collect(limit):
    q=load('main')
    ix=[NAMES.index(name) for name in FOLLOW]
    tiny._kernel()
    def task(i):
        return one(q['seed'][i],q['warm'][i,ix],q['late'][i][:,ix])
    with ThreadPoolExecutor(2) as pool:
        for i in range(0,limit,8):
            path=TMP/f'follow-{i:04}.npz'
            if not path.exists():
                tick=time.process_time()
                save(path,stack(list(pool.map(task,range(i,min(limit,i+8))))),tick)
    z=merge(sorted(TMP.glob('follow-[0-9]*.npz')))
    np.testing.assert_array_equal(z['seed'],q['seed'][:limit])
    np.savez_compressed(HERE/'follow.npz',**z)
    print('follow, all 32768 inputs replayed exactly',len(z['seed']),digest(*z.values()))


def report_follow():
    q=load('main')
    z=load('follow')
    n=len(z['seed'])
    np.testing.assert_array_equal(z['seed'],q['seed'][:n])
    ix=[NAMES.index(a) for a in FOLLOW]
    allw=np.concatenate([q['warm'][:n,ix,0][:,None],q['late'][:n,-1][:,ix][:,None],z['w']],axis=1)
    hits=(sides(allw)==0).astype(float)
    quality=np.stack([outcomes(w,FOLLOW) for w in allw[:,-1]])
    np.testing.assert_array_equal(hits[:,-1],quality[:,:,0]==0)
    print('follow',n,'digest',digest(*z.values()),'exact endpoints',n*len(ix))
    print('dates, bilateral',FOLLOW)
    for t,y in zip(np.r_[END,LAST,DATES],hits.transpose(1,0,2)):
        print(t,*y.sum(0).astype(int))
    print('warm losses, 32768 losses',((hits[:,0]>hits[:,-1]).sum(0)),((hits[:,1]>hits[:,-1]).sum(0)))
    print('accuracy, tie mass, choice disagreement with N at 65536',quality[:,:,[2,1,5]].mean(0))
    for a,b in [('N','S'),('T','IAC'),('IA','I'),('IC','I'),('Hi','Lo')]:
        i,j=FOLLOW.index(a),FOLLOW.index(b)
        diff=hits[:,:,i]-hits[:,:,j]
        estimate('65536 '+a+'−'+b,diff[:,-1])
        print('at 32768 different, same direction at 65536, new',(diff[:,1]!=0).sum(),
              (diff[:,1]*diff[:,-1]>0).sum(),((diff[:,1]==0)&(diff[:,-1]!=0)).sum())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['collect','report'])
    parser.add_argument('limit',nargs='?',type=int,default=128)
    args=parser.parse_args()
    if args.stage=='collect':
        collect(args.limit)
    else:
        report_follow()
