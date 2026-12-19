"""Which learned connections change? Compare paired output-targeting effects holding input site fixed."""
from sim import np, initial, radius, engine, trial, rows, load, CONTRAST
from study import methods, LANDMARKS
from analysis import idx,frame
from inference import means,ratio


def race():
    # Same short block rule at the registered auxiliary frames.
    f=load('predU')
    names=['N:race','L:race','V:race']
    jobs=zip(f['seed'],f['start'])
    def predict(item):
        return trial(item,names,block=8,end=4096,times=LANDMARKS)['snaps']
    radius()
    engine()
    y=np.stack(list(rows(jobs,predict)))
    long=load('longU')
    for j,t in enumerate([1024,2048,4096]):
        np.testing.assert_array_equal(y[:,frame(t),:4],long['snaps'][:,j,20:24])
    return y


def deltas(x):
    return x[:,[0,3]]-x[:,[1,2]]


def score(q,x,name):
    nonzero=(q*x>0)
    allmean=lambda z:z.mean((1,2))
    gain=2*x*q-q*q
    print('predictor',name,'same/n, opposite/n, forecast or actual zero, actual RMS',
          nonzero.mean(),(q*x<0).mean(),(q==0).mean(),(x==0).mean(),np.sqrt((x*x).mean()))
    if name=='polar':
        means(sign_accuracy=allmean(nonzero),input=nonzero[:,:,:2].mean((1,2)),
              recurrent=nonzero[:,:,2:6].mean((1,2)),output=nonzero[:,:,6:].mean((1,2)),
              absolute_gain=allmean(gain))
        print('per-site hit',np.round(nonzero.mean((0,1)),5))
        ratio('SSE gain over zero',allmean(gain),allmean(x*x))
        u=allmean(q*x)
        a=allmean(q*q)
        b=allmean(x*x)
        m=np.sqrt(a*b)
        means(cosine=np.divide(u,m,out=np.zeros_like(u),where=m>0))
    elif name=='race':
        ratio('SSE gain of race',allmean(gain),allmean(x*x))


def first_race(z,name):
    r=z['start']
    conflict=r[:,:2]*(r[:,8:]-r[:,6:8])>0
    early=z['early'][:,idx(methods('U','train'),name),0]
    early=np.where(early>0,early,4097)
    dfirst=early[:,:,2:]<early[:,:,:2]
    aonly=np.column_stack([dfirst[:,1,0],dfirst[:,2,1]])
    donly=np.column_stack([dfirst[:,2,0],dfirst[:,1,1]])
    diff=((aonly.astype(int)-donly)*conflict).sum(1)
    print(name,'initial conflicts, d first input only, output only',
          conflict.sum(),(aonly&conflict).sum(),(donly&conflict).sum())
    ratio('d-first advantage',diff,conflict.sum(1))


def summarize():
    f=load('predU')
    w=f['start']
    g=np.zeros((len(w),2,10))
    engine().population(len(w),w,radius(),g)
    simple=g[:,None,0,8:]*np.array([[[1,-1],[-1,1]]])
    direct=np.zeros((len(w),2,10))
    direct[:,:,8:]=simple
    direct[:,:,6:8]=-simple
    direct[:,:,:2]=-simple
    r=race()
    z=load('trainU')
    for j,key in enumerate('NLV'):
        print('TRANSMISSION',key)
        first_race(z,key)
        for t in [512,1536,4096]:
            print('age',t)
            a=frame(t)
            x=deltas(z['snaps'][:,a,4*j:4*j+4])
            y=deltas(f['snaps'][:,a,4*j:4*j+4])
            simple_race=deltas(r[:,a,4*j:4*j+4])
            score(y,x,'polar')
            score(simple_race,x,'race')
            print('initial directional input,output rates',*(float((direct[:,:,s]*x[:,:,s]>0).mean())
                  for s in [slice(0,2),slice(6,10)]))
            means(polar_gain_vs_race=(((x-simple_race)**2-(x-y)**2).mean((1,2))))


if __name__=='__main__':
    summarize()
