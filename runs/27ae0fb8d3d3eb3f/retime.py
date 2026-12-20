"""Deploy one physical movement at A. Entire network trains normally thereafter."""
from renew import *
from train import Chain,cuda,resources
from score import Test,arr,vet,METRICS
from endpoints import bounds
import torch as t

def deploy(c,j,pilot):
    n = c.n
    if pilot:
        s = read(file('devstate',4,65536))['s']
        d = read(file('rdev',4))
    else:
        s = read(file('sources',j))['s'][:,1]
        d = read(file('proposals',j))
    c.reset(s,65544,DEV+1100 if pilot else START+7450+j)
    c.w[:,:,272:].add_(cuda(d['delta']))
    frames,xs = [c.w.cpu().numpy()],[]
    for k,m in zip(TIMES,TIMES[1:]):
        c.advance(m-k)
        frames.append(c.w.cpu().numpy())
        xs.append(c.probes())
    w = np.stack(frames,1)
    assert np.isfinite(w).all()
    np.testing.assert_array_equal(w[:,:,LABELS.index('WD')],w[:,:,LABELS.index('jD')])
    if not pilot:
        store(file('deploy',j),w=w,x=np.stack(xs,1))
    return w,d['sigma']

def evaluate(j,weights,sigmas,rep,pilot):
    tic = monotonic()
    x = arr(weights).double()
    rows = []
    for i,w in enumerate(x):
        test = Test(DEV+1200+i if pilot else seed(j,i,2+rep))
        a = test.score(w,sigmas[i],chunk=2).cpu().numpy()
        vet(a)
        rows.append(a)
    if not pilot:
        store(file('retimed',j,0,rep),scores=np.stack(rows))
    print('retime',j,rep,'s',monotonic()-tic)

def contrasts(x):
    def get(arm,time=0):
        return x[:,TIMES.index(time),LABELS.index(arm),METRICS.index('Y')]
    dT = get('AT')-get('WT')
    return [
        ('T live - stale',.015,dT),
        ('T live - forecast',.01,get('AT')-get('BT')),
        ('T redose live - stale',.01,get('A5T')-get('W5T')),
        ('T new votes - stale',.01,get('VT')-get('WT')),
        ('T stale - new H',-.005,get('WT')-get('HT')),
        ('T stale - new C',-.005,get('WT')-get('CT')),
        ('live advantage T-D',.01,dT-(get('AD')-get('WD'))),
        ('T live advantage decay +8',.01,dT-(get('AT',8)-get('WT',8)))]

def report(x):
    names,cuts,vals = zip(*contrasts(x))
    b = np.random.default_rng(START+7902).multinomial(COUNT,np.full(COUNT,1/COUNT),size=20_000)/COUNT
    cv,interval = bounds(np.stack(vals,axis=1),b)
    print(f'Joint central 95% start bootstrap, max standardized critical {cv:.6f}')
    print('All oriented above registered bound. Start signs strictly positive / zero / negative.')
    flags = []
    for name,cut,(v,l,h),a in zip(names,cuts,interval,vals):
        flag = 'pass' if l>cut else 'opposite' if h<cut else 'unresolved'
        flags.append(flag)
        print(f'{name:27s} >{cut:.3f} {v:+.6f} [{l:+.6f},{h:+.6f}] {flag:10s} {(a>0).sum()}/{(a==0).sum()}/{(a<0).sum()}')
    print('pass,opposite,unresolved',*(flags.count(k) for k in ('pass','opposite','unresolved')))

def result(rep):
    return np.concatenate([read(file('retimed',j,0,rep))['scores'] for j in range(COUNT//GROUP)])

if __name__=='__main__':
    command = sys.argv[1]
    if command=='report':
        for rep in map(int,sys.argv[2:]):
            report(result(rep))
    else:
        pilot = command=='pilot'
        c = Chain(4 if pilot else GROUP,len(LABELS))
        for j in range(1 if pilot else COUNT//GROUP):
            w,sigma = deploy(c,j,pilot)
            for r in range(1 if pilot else 2):
                evaluate(j,w,sigma,r,pilot)
        resources()
