"""When does a rank pairing commit the record gate? All prefixes retain both Adam moments."""
import sys
from time import process_time
from cohort import *
from roles import best

CUT=8192
RELEASE=65536
SEQUENCE=('NC','ND','CD','DC','CN','DN','CU','DU','NN')
# First letter until CUT, second letter after CUT. Duplicate strings denote equal sources in Chain.
POLICY=('C','D','DD','CC','N','NN','U','UU','N')


def score(w,x):
    a,r,_=w
    gamma,u=impulse.pulse(w)
    h,p=field.states(w,x)
    top=x[:,:9].max(1).clip(0)
    rms=np.sqrt(np.mean((gamma-1)**2,axis=1))
    v=np.sqrt(np.mean((h[-2]@r.T+top[:,None]*a)**2,0))/abs(a)
    spread=h[-1].std(0)
    def margin(value):
        pos,neg=[best(value,mask) for mask in (a>0,a<0)]
        return np.log((value[neg]+1.e-12)/(value[pos]+1.e-12))
    return np.r_[margin(v),margin(rms),margin(1/abs(a)),margin(1/(1e-12+spread)),
                 a[v.argmin()]>0,a[rms.argmin()]>0,-r[best(rms,a>0),best(rms,a>0)],
                 v.min(),rms.min(),v.argmin(),rms.argmin(),(x.argsort(1)[:,-2]==p.argmax(1)).mean()]


def predict():
    out=[]
    for g in range(0,COUNT,GROUP):
        d=load(file('main',g))
        for j,w in enumerate(d['snap'][:,:,:,0]):
            x=np.random.default_rng([PROBE+1980,g+j]).normal(size=(4096,10))
            out.append([score(unpack(w[MAIN.index(k),MARKS.index(CUT)]),x) for k in 'NCD'])
        print('cut',g+GROUP,'CPU',round(process_time(),2))
    put(ROOT/'window_pred.npz',features=np.stack(out),arms=np.array(list('NCD')))


def skip(tr,seed,count):
    # Advance only the generator. Verified by the NN replay at every retained checkpoint.
    import torch as th
    th.cuda.manual_seed(int(seed))
    for _ in range(count):
        tr.inputs()


def cross(tr,d,g,dev=False):
    from train import monotonic
    start=monotonic()
    ids=[list(d['arms']).index(k[0]) for k in SEQUENCE]
    age=np.array([512,1024,4096,8192,16384,65536]) if dev else np.array(MARKS)
    src=d['snap'][:,ids,list(age).index(CUT)]
    seed=DEV+510 if dev else TRAIN+g
    tr.start(src,CUT,seed)
    skip(tr,seed,CUT)
    grid=d['steps'][d['steps']>CUT]
    result=tr.frames(grid)
    i=list(d['arms']).index('N')
    ref=d['w'][:,i,-len(grid):]
    np.testing.assert_array_equal(result['x'],d['x'][:,-len(grid):])
    np.testing.assert_array_equal(result['w'][:,-1],ref)
    np.testing.assert_array_equal(result['state'][:,-1],d['state'][:,i])
    print('common stream, NN weights and Adam exact',g,round(monotonic()-start,2))
    return dict(w=result['w'],steps=grid,arms=np.array(SEQUENCE))


def pilot():
    from train import Chain,resources
    d=load(CACHE/'dev32_65536.npz')
    d['steps']=np.array([128,512,1024,2048,4096,8192,16384,32768,65536])
    q=cross(Chain(32,POLICY),d,0,True)
    put(CACHE/'devcross.npz',**q)
    resources()


def training(begin,end):
    from train import Chain,resources
    tr=Chain(GROUP,POLICY)
    for g in range(begin,end,GROUP):
        q=cross(tr,load(file('main',g)),g)
        put(file('window',g),**q)
    resources()


def assess(dev,repeat=False):
    out=[]
    for g in range(0,32 if dev else 128 if repeat else COUNT,GROUP):
        old=load(CACHE/'dev32_65536.npz' if dev else file('main',g))
        d=load(CACHE/'devcross.npz' if dev else file('window',g))
        for j,w in enumerate(d['w'][:,:,-1]):
            p=np.random.default_rng([DEV+928 if dev else (2336000 if repeat else TEST)+g+j,4]).normal(size=(4096,10))
            arr=np.concatenate((w,old['w'][j,[list(old['arms']).index(k) for k in 'CD'],-1]),0)
            out.append([score(unpack(row),p) for row in arr])
        print('window end',g+len(d['w']),'CPU',round(process_time(),2))
    arms=SEQUENCE+('CC','DD')
    if dev:
        for name,q in zip(arms,np.mean(out,0)):
            print(name,np.round(q,3))
    else:put(ROOT/('window_repeat.npz' if repeat else 'window_obs.npz'),features=np.stack(out),arms=np.array(arms))


if __name__=='__main__':
    mode=sys.argv[1]
    dict(forecast=predict,pilot=pilot,dev=lambda:assess(True),held=training,
         score=lambda:assess(False),repeat=lambda:assess(False,True))[mode](*map(int,sys.argv[2:]))
