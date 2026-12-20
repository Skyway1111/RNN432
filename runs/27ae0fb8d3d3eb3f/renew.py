"""Retargeting experiment. Keep the chosen rival, closeness weights and activations separate."""
import sys
from time import monotonic
from panel import *
from second import join

FACTORS = ('W','B','A','V','H','C','G','w','j','W5','A5','B5')
TASKS = ('D','T','M')
LABELS = ('N',)+tuple(m+t for m in FACTORS for t in TASKS)
TIMES = (0,1,2,4,8,32,128)

def seed(j,i,k):
    return [START+7500+GROUP*j+i,k]

class Point:
    def __init__(self,w,q,y,x):
        self.w = w
        self.h = hidden(q,w).reshape(-1,16)
        o = split(w)[2]
        z = (self.h@o.T).reshape(len(y),4,10)
        C = self.h.T@self.h/len(self.h)
        self.P = np.linalg.inv(C+np.eye(16)*RIDGE*max(C.trace()/16,1e-25))
        gap = np.diff(np.sort(hidden(x,w)@o.T,axis=1)[:,-2:],axis=1)
        self.sigma = max(.25*np.sqrt(np.mean(gap**2)),1e-12)
        _,r,within,bottleneck,j = cells(z,y)
        i = np.arange(len(y))
        self.target,self.other,self.cell = y[i,j],r[i,j],j
        self.inside = within[i,j]
        self.mass = np.exp(-.5*(bottleneck[i,j]/self.sigma)**2)
        self.mass /= max(self.mass.sum(),1e-100)
        self.y = y

    def votes(self,weight):
        y = self.y
        i,k = np.arange(len(y)),np.arange(4)
        vd,vm = np.zeros((2,len(y),4,10))
        vd[i[:,None],k,y] = weight[:,None]/4
        vd[i[:,None],k,y[:,[1,0,3,2]]] = -weight[:,None]/4
        mass = np.where(self.inside,1.,2.)*weight
        vm[i,self.cell,self.target] = mass
        vm[i,self.cell,self.other] = -mass
        return np.stack([vd,vm-vd,vm]).reshape(3,-1,10)

def move(v,h,P):
    vec = (v.transpose(0,2,1)@h@P).reshape(3,160)
    norms = np.linalg.norm(vec,axis=1,keepdims=True)
    return np.divide(vec,norms,out=np.zeros_like(vec),where=norms>1e-24)

def propose(states,cal,fit,check=False):
    w,a,b = [Point(row,*cal) for row in states]
    v0 = w.votes(w.mass)
    va = a.votes(a.mass)
    vb = b.votes(b.mass)
    directions = dict(W=move(v0,w.h,w.P),B=move(vb,b.h,b.P),A=move(va,a.h,a.P),
        V=move(va,w.h,w.P),H=move(v0,a.h,w.P),C=move(v0,w.h,a.P),G=move(va,a.h,w.P),
        w=move(w.votes(a.mass),w.h,w.P),j=move(a.votes(w.mass),w.h,w.P))
    # j changes only the bottleneck. It must preserve the interaction direction D.
    np.testing.assert_allclose(directions['j'][0],directions['W'][0],atol=1e-13)
    vectors = {m+t:row for m,g in directions.items() for t,row in zip(TASKS,g)}
    wnames = ['W'+t for t in TASKS]
    primary,first = crossing(w.w,*fit[:2],vectors,wnames)
    fresh,second = crossing(a.w,*fit[:2],vectors,[key for key in vectors if key[0] in 'WAB'])
    delta = np.zeros((len(LABELS),160))
    for i,name in enumerate(LABELS[1:],1):
        key = name[0]+name[-1]
        dose = fresh[key] if '5' in name else primary['W'+name[-1]]
        delta[i] = vectors[key]*dose
    if check:
        for model,method in [(w,'W'),(a,'A5')]:
            alt = design(model.w,cal,fit)
            for t in TASKS:
                np.testing.assert_allclose(delta[LABELS.index(method+t)],alt['delta'][ARMS.index(t)],atol=1e-11)
    matches = np.stack([w.cell==a.cell,w.other==a.other,(w.cell==a.cell)&(w.other==a.other),
                        (b.cell==a.cell)&(b.other==a.other)],1)
    similarity = np.stack([(v*directions['A']).sum(-1) for v in directions.values()])
    return dict(delta=delta,first=first,second=second,sigma=np.array(a.sigma),cos=similarity,
                matches=a.mass@matches,overlap=np.array([np.minimum(a.mass,r.mass).sum() for r in (w,b)]))

def pilot():
    # Development weights are deliberately not eight-step siblings.
    w = read(file('devstate',4,65536))['s'][:,0].astype(float)
    rows = [propose(np.roll(w,i,axis=0)[:3],panel(DEV+1060+i,NCAL,NCAL),
                    panel(DEV+1070+i,NDOSE),True) for i in range(4)]
    store(file('rdev',4),**join(rows))
    print('independent D/T/M directions and damage doses passed')

def prepare(j):
    tic = monotonic()
    weights = read(file('sources',j))['s'][:,:,0].astype(float)
    rows = [propose(w,panel(seed(j,i,0),NCAL,NCAL),panel(seed(j,i,1),NDOSE),i==0)
            for i,w in enumerate(weights)]
    store(file('proposals',j),**join(rows))
    print('renewal direction fit',j,'s',monotonic()-tic)

if __name__=='__main__':
    if sys.argv[1]=='pilot':
        pilot()
    else:
        for j in range(COUNT//GROUP):
            prepare(j)
