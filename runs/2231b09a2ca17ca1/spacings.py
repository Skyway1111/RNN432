"""Which of rank frequencies, CE residuals or hidden Jacobians explains the reversal?"""
from orbits import orbit,edges
from response import AGES
from paired import Table
from spec import *
from time import process_time
import sys

MODES=('R','uniform','residual','max')
COLS=('A-B','C-H','frequency','power','angle','near fraction','weight','alpha','mean square','centered')


def components(g,near):
    x=g.reshape(len(near),6,-1)
    s=near*2.-1
    mom=(x*x).sum(2).mean(1)
    v=mom.mean()-(g.mean(0)**2).sum()
    def corr(indices):
        i,j=edges(indices)
        return (x[:,i]*x[:,j]).sum(2).mean(1)
    e=(corr([1,0,2])-corr([0,2,1]))/v
    signed=np.mean(s*e)
    t=s.mean()
    r=np.sum(mom*s)/mom.sum()
    return [e.mean(),signed,t*e.mean(),(r-t)*e.mean(),signed-r*e.mean(),near.mean(),(r+1)*.5]


def analyze(w,x):
    z,slots,near=orbit(x)
    y=z.reshape(-1,10)
    labels=np.eye(10)[slots[:,:,1].ravel()]
    h,p=field.states(w,y)
    def gradient(f):
        d=field.backward(w,h,f)
        return (d[:,1:].swapaxes(1,2)@h[1:-1].swapaxes(0,1)).reshape(len(y),256)
    m=np.eye(10)[slots[:,:,0].ravel()]
    alpha=((p*m).sum(1).mean()-.1)/.9
    out=[]
    for g in (gradient(p-labels),gradient(.1-labels),p-labels,
              .1*(1-alpha)+alpha*m-labels):
        out.append(components(g,near)+[alpha,(g*g).mean(),g.var(0).mean()])
    # Independent closed form under a mixture of uniform and pure maximum logits.
    expected=-10*alpha*(2+alpha)/(9*(1+alpha*alpha)+2*alpha)
    np.testing.assert_allclose(out[-1][0],expected*out[-1][-2]/out[-1][-1],atol=1.e-11)
    return np.array(out)


def table(z):
    t=Table(len(z),BOOT+2)
    print('rank and sensitivity decomposition n',len(z),*COLS)
    for j,age in enumerate(AGES):
        for k,name in enumerate(MODES):print(age,name,z[:,j,k].mean(0).round(6))
        for k,name in enumerate(MODES):
            for a in (0,1):t.add(f'{age} {name} {COLS[a]}',z[:,j,k,a])
        for k in (2,3,4,5,6):t.add(f'{age} R {COLS[k]}',z[:,j,0,k])
        for k in (1,2,3):
            for a in (0,1):
                t.add(f'{age} {MODES[k]}−R {COLS[a]}',z[:,j,k,a]-z[:,j,0,a])
    t.report()


def acquire(dev):
    if dev:
        from az import zoo
        states=[[zoo.checkpoint(i,t*1024) for t in AGES] for i in range(5)]
    else:states=[[unpack(w) for w in q[:,0]] for q in load(ROOT/'prefix.npz')['state']]
    out=[]
    for i,steps in enumerate(states):
        x=np.random.default_rng([DEV+1860+i if dev else 2338300+i,1]).normal(size=(2048,10))
        out.append([analyze(w,x) for w in steps])
        if (i+1)%16==0:print('spacing',i+1,'CPU',process_time())
    if dev:table(np.stack(out))
    else:put(ROOT/'spacings.npz',data=np.stack(out),modes=np.array(MODES),columns=np.array(COLS))


if __name__=='__main__':
    if sys.argv[1]=='report':table(load(ROOT/'spacings.npz')['data'])
    else:acquire(sys.argv[1]=='dev')
