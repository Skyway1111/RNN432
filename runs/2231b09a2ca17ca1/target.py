"""Selective pairing of five assigned slots, complementary choices at equal mean update input."""
import sys
from spec import *

TREAT = ('N','U','D','A','B','C','H','F','L','R','CD','DC','CN','NC','D/C','N/C','BA','AB')
COLOR = ('P','Q','PX','QY','PD','QD','DP','DQ','DC','X','Y','G','Z','I','D/P','D/Q')
DATES = (128,256,512,768,1024,1536,2048,3072,4096,8192,16384)


def dev(n):
    from train import Chain,init,monotonic,resources
    ch = Chain(n,COLOR)
    mask = masks(DEV+787,n)
    ch.start(init(DEV+500,n),0,DEV+510,mask)
    t = monotonic()
    result = ch.frames(DATES,(512,1024,2048,4096))
    print('dev',n,'seconds',monotonic()-t)
    put(CACHE/f'color{n}.npz',mask=mask,arms=np.array(COLOR),**result)
    resources()


def targets(w,x):
    a,r,o = w
    h,p = field.states(w,x)
    z = h[-1]@o.T
    choice = np.argmax(z,1)
    m,y,t = (-x).argsort(1)[:,:3].T
    i = np.arange(len(y))
    # Center the scores to remove unidentifiable common logit shifts.
    z = z-z.mean(1,keepdims=True)
    counts = np.bincount(y,minlength=10)
    def avg(q,b=y):
        return np.bincount(b,weights=q,minlength=10)/np.bincount(b,minlength=10).clip(1)
    return np.stack([np.bincount(choice,minlength=10)*10/len(y),
                     avg(choice==y),avg(choice==m),avg(choice==t),avg(choice==m,m),
                     avg(z[i,y]),avg(z[i,m],m),avg(z[i,t],t),z.mean(0),z.std(0),
                     np.linalg.norm(o-o.mean(0),axis=1),np.mean(z*x,axis=0)])


def inspect(n):
    z = load(CACHE/f'color{n}.npz')
    m = colors(z['mask'])
    arms = list(z['arms'])
    for i,t in enumerate(DATES):
        if t not in (256,512,1024,2048,4096,8192,16384): continue
        print('time',t,'choice, hit, wrong1, wrong3, take max, scores y,m,t,mean,sd,readout norm, linear')
        v = []
        for j,w in enumerate(z['w'][:,:,i]):
            panel = np.random.default_rng(DEV+600+j).normal(size=(2048,10))
            v.append(np.stack([targets(unpack(k),panel) for k in w]))
        v = np.stack(v)
        for a,b in [('P','Q'),('PD','QD'),('DP','DQ'),('D/P','D/Q'),('X','Y'),('G','Z')]:
            effect = ((v[:,arms.index(a)]-v[:,arms.index(b)])*m[:,None]).mean(2)
            print(a,b,' '.join(f'{q:.4f}' for q in effect.mean(0)), 'sd',effect.std(0)[:2].round(3))


if __name__=='__main__':
    dict(dev=dev,inspect=inspect)[sys.argv[1]](int(sys.argv[2]))
