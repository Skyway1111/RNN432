"""Unseen-batch uncertainty. The score is half the categorical Brier, given the entire input."""
import sys,time
from report import boot,band,ratio,fmt,data,sign
from study import *
NAMES=['hold','truth','sibling','endpoint','L','sample','k2','k4','k8','k16','k32']
banklib=C.CDLL(str(TMP/'law.so'))
banklib.law.argtypes=[C.c_int]*3+[C.c_void_p]*4
banklib.law.restype=None

def batch(g,i,f,z,bank,size):
    d,n=sz(g)
    p=Prefix(raw(g)[0][i,0].astype(float),draw(g,i,3,size),d)
    actual=p.full(z['delta'][i])[0]
    sibling=p.full(z['sib'][i])[0]
    x=f['steps'][i,0]
    mean=p.full(x)[0]
    linear=p.linear(x)
    records=[]
    for mode in ('full','L'):
        ensemble=[p.full(v)[0] if mode=='full' else p.linear(v) for v in bank]
        frames=[p.base,actual,sibling,mean,linear,*ensemble]
        w,r,_,_=p.arrays(frames)
        scores=np.zeros((len(NAMES),len(p.x),11))
        banklib.law(d,n,len(p.x),*ptr(p.labels,w,r,scores))
        np.testing.assert_allclose(scores[:,:,0],scores[:,:,2]-scores[:,:,3],atol=1.e-11)
        avg=scores.mean(1)
        fullcats=['actual','sibling','endpoint','L']
        if size==f['config'][3]:
            for k,name in enumerate(fullcats,1):
                row=z['metrics'][i,list(z['keys']).index(name)]
                np.testing.assert_allclose(avg[k,[1,4,5,7,8]],row[[2,2,3,0,1]],atol=1.e-11)
        errors=abs(scores[:,:,[1,7,8]]-scores[1:2,:,[1,7,8]]).mean(1)
        # Check distributional Brier identity against an independent two-prediction calculation.
        if i==0:
            a=p.sweep([p.base,actual,*ensemble[:2]])[0]
            miss=(a[0,:,2]+a[1:,:,2]-a[1:,:,31]-a[1:,:,3]).mean(0)
            b=p.sweep([p.base,*ensemble[:2]])[0]
            distance=b[0,:,2]+b[1,:,2]-b[1,:,31]-b[1,:,3]
            np.testing.assert_allclose(scores[6,:,0],miss-.25*distance,atol=1.e-10)
        records.append(np.column_stack([avg,errors]))
    return np.stack(records)

def run(g,count,size):
    z=data(g,'live')
    f=data(g,'forecast')
    if (HOME/f'forecast{g}.npz').exists():
        with np.load(HOME/f'forecast{g}.npz') as p: bank=p['bank']
    else:
        bank=np.stack([prior(g,i)[2] for i in range(len(f['ids']))])
    with np.load(HOME/f'seal{g}.npz') as seal: assert digest(bank)==seal['bank_sha256'].item()
    start=time.monotonic()
    scores=[]
    for i in range(count):
        scores.append(batch(g,i,f,z,bank[i],size))
        if i==0 or (i+1)%16==0: print('ensemble',g,i+1,'elapsed',round(time.monotonic()-start,2))
    save((HOME if count==128 else TMP)/f'law{g}.npz',scores=np.stack(scores),size=np.array(size))

def report(g):
    z=data(g,'law')
    y=z['scores']
    B=boot(len(y),5209950+g)
    print('Empirical next-batch law, on original test prefixes, known pre-step prediction bank, g=',g,'size=',z['size'])
    print('Half Brier for all winners. One-hot forecasts reduce to mismatch. Modal F1 ties prefer no change.')
    for k,method in enumerate(['full','L']):
        q=y[:,k]
        print(method,'model halfBrier, predicted switches, modal F1, switch Brier, G A, start sign G A, prefix MAE G A, start MSE G A /zero')
        for j,name in enumerate(NAMES):
            col=q[:,j]
            g0=q[:,1,7:9]
            print(name,band(B@col[:,0]),fmt([col[:,1].mean(),
                2*col[:,5].sum()/(q[:,1,1]+col[:,4]).sum(),col[:,10].mean(),
                *col[:,7:9].mean(0),*sign(col[:,7:9],g0).mean(0),*col[:,12:14].mean(0),
                *(((col[:,7:9]-g0)**2).sum(0)/(g0**2).sum(0))]))
        print('independent sibling noise floor unbiased estimate',band(B@(.5*q[:,2,0])))
        print('k32 minus sibling noise floor',band(B@(q[:,-1,0]-.5*q[:,2,0])))
        print('estimate within-bank oracle halfBrier by U-statistic',band(B@(q[:,-1,3]*(32/31))))
        print('k32 improvement over point',band(1-ratio(B@q[:,-1,0],B@q[:,3+k,0])))
        print('direct estimate of signed G,A mean bias, point then ensemble vs actual')
        for j in (3+k,-1): print(NAMES[j],*[band(B@(q[:,j,c]-q[:,1,c])) for c in (7,8)])

if __name__=='__main__':
    if sys.argv[1]=='report': report(int(sys.argv[2]))
    else: run(*map(int,sys.argv[1:]))
