"""Held outcomes for the eleven additional feedback contrasts."""
import sys
from time import monotonic
import torch as t
from second import *
from score import Test,arr,vet,METRICS
from endpoints import bounds

def grade(age,j,rep,pilot=False):
    tic = monotonic()
    path = file('devfeedback',4,age) if pilot else file('feedback',j,age,rep)
    with np.load(path,allow_pickle=False) as f:
        weights = arr(f['w']).double()
    if pilot:
        sigma = np.ones(len(weights))
    else:
        with np.load(file('newfit',j,age)) as f:
            sigma = f['stats'][:,0,0]
    rows = []
    for i,w in enumerate(weights):
        test = Test(DEV+900+i if pilot else keys(j,i,2+rep))
        obs = test.score(w,sigma[i],chunk=2).cpu().numpy()
        vet(obs)
        rows.append(obs)
    if not pilot:
        store(file('graded',j,age,rep),scores=np.stack(rows))
    print('score feedback',age,j,rep,len(weights),'elapsed',monotonic()-tic)

def select(x,group,edit,time,key='Y'):
    i = 0 if group=='N' else LABELS.index(group+edit)
    return x[:,TIMES.index(time),i,METRICS.index(key)]

def questions(x):
    def diff(m,time=8):
        return select(x,m,'T',time)-select(x,m,'D',time)
    def mid(m):
        return select(x,m,'M',8,'I')
    return [
        ('Z-F T-D +8',.02,diff('Z')-diff('F')),
        ('O-B T-D +8',.01,diff('O')-diff('B')),
        ('X-I T-D +8',.01,diff('X')-diff('I')),
        ('r-h T-D +8',.01,diff('r')-diff('h')),
        ('o-b T-D +8',.005,diff('o')-diff('b')),
        ('x-i T-D +8',0,diff('x')-diff('i')),
        ('B-Z M I hit +8',.02,mid('B')-mid('Z')),
        ('F D-T +128',0,-diff('F',128)),
        ('O-F T-D +128',.01,diff('O',128)-diff('F',128)),
        ('local RMS T-D at onset',.015,diff('Q',0)),
        ('local RMS T-D loss +128',.02,diff('Q',0)-diff('Q',128))]

def report(x):
    names,cuts,vals = zip(*questions(x))
    matrix = np.stack(vals,axis=-1)
    assert matrix.shape==(COUNT,11)
    boot = np.random.default_rng(START+7901).multinomial(COUNT,np.full(COUNT,1/COUNT),size=20_000)/COUNT
    cv,interval = bounds(matrix,boot)
    print(f'Joint central 95% start bootstrap, max standardized critical {cv:.6f}')
    print('All oriented above registered bound. Start signs strictly positive / zero / negative.')
    flags = []
    for name,cut,(v,l,h),a in zip(names,cuts,interval,vals):
        flag = 'pass' if l>cut else 'opposite' if h<cut else 'unresolved'
        flags.append(flag)
        print(f'{name:27s} >{cut:.3f} {v:+.6f} [{l:+.6f},{h:+.6f}] {flag:10s} {(a>0).sum()}/{(a==0).sum()}/{(a<0).sum()}')
    print('pass,opposite,unresolved',*(flags.count(k) for k in ('pass','opposite','unresolved')))
    return interval

def get(age,rep):
    return np.concatenate([read(file('graded',j,age,rep))['scores'] for j in range(COUNT//GROUP)])

if __name__=='__main__':
    mode,*args = sys.argv[1:]
    if mode=='report':
        for rep in map(int,args):
            report(get(65536,rep))
    else:
        from train import resources
        t.cuda.set_per_process_memory_fraction(.3)
        if mode=='pilot':
            grade(65536,0,0,True)
        else:
            assert mode=='run'
            for arg in args:
                age,rep = map(int,arg.split('/'))
                for j in range(COUNT//GROUP):
                    grade(age,j,rep)
        resources()
