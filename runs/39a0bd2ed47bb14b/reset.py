"""Erase three edges and their optimizer memory at the cut, then relearn on the original stream."""
from acquire import *
from pack import write,load
from early import BRANCH,CMP
from score import panels,measure,selected_rows
from study import Draw,Scores
from features import path

GRID = ACTIVE[:5]


def erase(ix,w):
    z = w.copy()
    ids = 16+16*ix[:,1:4]+ix[:,:1]
    np.put_along_axis(z,ids[:,None,:],0.,axis=-1)
    return z


def preflight():
    data = load(HERE/'calibration.npz')
    w,ix = data['state'],data['sites']
    z = erase(ix,w)
    delta = np.where(z!=w,1.,0.)
    np.testing.assert_array_equal(delta.sum(-1),np.full((len(w),3),3.))
    assert not any(np.linalg.norm(path(s[0])[i[1:4],i[0]]) for i,s in zip(ix,z))
    print('Three coordinates reset in W and both moments for each archive start, no other changes')


def train(n,replay,skip=0):
    assert n%BLOCK==0 and 0<n<=256
    tr = Trainer(setup(),GROUP,BRANCH)
    ids = load(HERE/'pred.npz',['sites'])['sites']
    for i in range(skip,n,BLOCK):
        t = time.monotonic()
        first = F+i
        ix = ids[i:i+BLOCK]
        z = erase(ix,saved('prefix',first,'state')[:,0])
        rows = []
        for j in range(0,BLOCK,GROUP):
            sl = slice(j,j+GROUP)
            tr.start(z[sl],CUT,first+j+2000000,ix[sl])
            rows.append(tr.frames(CUT,GRID))
        out = pieces(rows)
        lens = out['log'][:,:,0]
        assert abs(lens/lens[:,:1]-1).max()<1.e-5
        np.testing.assert_array_equal(out['x'],saved('active',first,'x')[:,:len(GRID)])
        q = selected_rows(out['w'],ix)
        np.testing.assert_array_equal(q[:,BRANCH.index('B')],0.)
        print('replay' if replay else 'saved','reset',first,store('reset',first,out,replay),
              'max norm errors',out['log'][:,:,6:].max((0,1)),'seconds',round(time.monotonic()-t,3))
    resources()


def score(n):
    ix = load(HERE/'pred.npz',['sites'])['sites'][:n]
    d = pieces([saved('reset',F+i) for i in range(0,n,BLOCK)])
    w = d['w'][:,:,-1]
    m = measure(w,ix,panels(),BRANCH,CMP)
    write('reset',dict(**m,w=w,values=selected_rows(d['w'],ix),log=d['log']),True)


def report():
    d = load(HERE/'reset.npz')
    s = Scores(d,BRANCH,GRID)
    n = len(d['w'])
    b = Draw(n)
    ix = load(HERE/'pred.npz',['sites'])['sites'][:n]
    print('Exploratory reset',F,F+n-1,'W,m,v reset on three entries. Same batches. Steps',GRID)
    print('Mean share negative over steps; raw inhibitory mean, qlog, any Q>1, Y, V, strict six, iid')
    keys = ['raw','qlog','Y','V','six','acc']
    anyhit = {}
    for k,arm in enumerate(BRANCH):
        frac = (d['values'][:,k]<0).mean((0,2))
        anyhit[arm] = np.array([path(w)[loc[1:4],loc[0]].max()>1 for w,loc in zip(d['w'][:,k],ix)])
        x = [s(arm,key).mean() for key in keys]
        print(arm,*frac.round(7),*np.round(x[:2]+[anyhit[arm].mean()]+x[2:],7))
    assert np.all(s('B','q')==0)
    for a in 'NS':
        b.mean('negative share '+a,s(a,'inh'),.5)
    for ab in ('SR','NR','CS','CB','ZA','UR','VR'):
        b.rows({ab+' '+k:s.pair(ab,k) for k in ['inh',*keys]})
        b.mean(ab+' any Q>1',anyhit[ab[0]].astype(float)-anyhit[ab[1]])
    print('Absolute maximum normalized-step discrepancy',d['log'][:,:,6:].max((0,1)))


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='check':
        preflight()
    elif stage=='train':
        train(int(sys.argv[2]),'replay' in sys.argv,BLOCK if 'rest' in sys.argv else 0)
    elif stage=='score':
        score(int(sys.argv[2]))
    else:
        assert stage=='report'
        report()
