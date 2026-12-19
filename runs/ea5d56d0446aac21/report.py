"""Paired start bootstrap and analysis of stored exact per-prefix scores."""
import sys
from study import *
from forecast import ARM_NAMES

EXTRA=['soft1','condSoft1','soft.25','condSoft.25','condRaw','raw','zero']
def data(g,tag):
    folder=HOME if g<4 else TMP
    a=folder/f'{tag}{g}.npz'
    if tag=='forecast' and not a.exists(): a=folder/f'seal{g}.npz'
    with np.load(a) as z: return {k:z[k] for k in z.files if k!='bank'}

def sign(x,y): return .5+.5*np.sign(x)*np.sign(y)
def ratio(a,b): return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
def f1(m,pos=2): return ratio(2*m[...,pos+1],m[...,pos]+m[...,:1,pos])
def fmt(x): return ' '.join(f'{q:.8f}' for q in np.ravel(x))
def ci(x): return np.quantile(x[1:],[.025,.975])
def band(x): return f'{x[0]:.8f} [{fmt(ci(x))}]'

def boot(n,seed):
    z=rng(seed).multinomial(n,np.full(n,1/n),size=10000)
    return np.vstack([np.ones(n),z])/n

def selected(f,z):
    a=z['arms']
    effect=a[:,:,0]-a[:,:,1]
    ix,s=f['selection'][:len(a)].transpose(2,0,1)
    sample=np.arange(len(a))[:,None]
    observed=effect[sample,ix]*s[:,:,None]
    pred=f['contrast'][:len(a)]
    predicted=pred[sample,np.zeros_like(ix),ix]*s
    return observed,predicted,effect

def primary(f,z,g,repeat=False,verbose=True):
    n=len(z['ids'])
    B=boot(n,5209900+g+10*int(repeat))
    q=z['metrics']
    names=list(z['keys'])
    assert list(z['measures'])==METRICS
    pooled=(B@q[:,:,:10].reshape(n,-1)).reshape(len(B),len(names),10)
    I=names.index
    F=f1(pooled); WW=f1(pooled,4)
    A=F[:,I('condL')]; E=F[:,I('L')]
    G=z['level'][:,:,0]
    errors=z['errors'][:,:,0]
    ce=B@errors[:,I('condL')]
    gmae=ratio(ce,B@errors[:,-1])
    obs,pred,all_effect=selected(f,z)
    diff=obs[:,:,0]
    lift=diff[:,0]
    vals=[
        ('P1 conditional F1',A,.78,1),
        ('P1 F1 margin over cap',A-F[:,I('condCap')],.08,1),
        ('P1 conditional wrong-wrong F1',WW[:,I('condL')],.70,1),
        ('P1 prefix |G error| / zero',gmae,.40,-1),
        ('P2 prospective F1',E,.52,1),
        ('P2 F1 margin over drift',E-F[:,I('drift')],.05,1),
        ('P2 start G sign',B@sign(G[:,0],G[:,I('L')]),.65,1),
        ('P3 G contrast',B@lift,.0001,1),
        ('P3 G positive',B@(lift>0),.68,1),
        ('P3 G vs first',B@(lift-diff[:,-1]),.0001,1)]
    print('Pointwise 95% paired start percentile, 10000 draws, bootstrap PCG64',5209900+g+10*int(repeat))
    passed=[]
    for name,x,target,side in vals:
        ok=ci(x*side)[0]>target*side
        passed.append(ok)
        print('pass' if ok else 'MISS',name,band(x),'>' if side==1 else '<',target)
    print('clear',sum(passed),'of',len(passed),'P3 positive',np.sum(lift>0),'/',n)
    print('Adam max abs discrepancy to numpy grad w m v and numpy with same gradient w m v',fmt(z['check'].max(0)))
    print('rotation residuals max norm, edit distance spread, directional CE, actual and estimate',
          z['match'].max(0),f['matches'][:n].max(0))
    if not verbose: return
    print('Pooled integrated change, wrong-wrong, gain, loss; G per-prefix and per-start')
    print('method switch F1 wwF1 gainF1 lossF1 G A |prefixGerr|/0 |startGerr|/0 MSEstartG/0 sgnG |startAerr|/0 sgnA')
    avg=q.mean(0)
    S=z['level']
    for j,name in enumerate(names+EXTRA):
        x=S[:,j]; y=S[:,0]
        b=np.r_[avg[j,2],*[f1(avg,c)[j] for c in (2,4,6,8)]] if j<len(names) else np.full(5,np.nan)
        print(name,fmt([*b,*x.mean(0),errors[:,j].mean()/errors[:,-1].mean(),
                        abs(x[:,0]-y[:,0]).mean()/abs(y[:,0]).mean(),np.sum((x[:,0]-y[:,0])**2)/np.sum(y[:,0]**2),
                        sign(x[:,0],y[:,0]).mean(),abs(x[:,1]-y[:,1]).mean()/abs(y[:,1]).mean(),
                        sign(x[:,1],y[:,1]).mean()]))
    print('F1 contrasts conditional or prospective minus alternatives')
    for base,rivals in [('condL',('condHalf','condFrozen','condTwo','condOld')),
                        ('L',('endpoint','half','frozen','cap','two','old','single','sibling','plug','driftEnd'))]:
        for rival in rivals: print(base,rival,band(F[:,I(base)]-F[:,I(rival)]))
    print('real change and wrong-wrong',band(B@q[:,0,2]),band(B@q[:,0,4]))
    print('ordered transfer, all slots. Exact Gaussian mass per input')
    print('columns',' '.join(METRICS))
    for j in [I(k) for k in ('actual','condL','condCap','L','drift','endpoint')]: print(names[j],fmt(avg[j]))
    print('fraction of switches; conditional and ex ante exact-hit recall')
    for c in [4,6,8,10,12,14,16,32]:
        r=B@q[:,0,c]
        print(METRICS[c],band(ratio(r,B@q[:,0,2])),*[band(ratio(B@q[:,I(s),c+1],r)) for s in ('condL','L')])
    for j in [22,23,24]: print('fraction of gross G',METRICS[j],band(ratio(B@q[:,0,j],B@q[:,0,21])))
    print('increase, decrease in G',fmt([(avg[0,21]+avg[0,0])/2,(avg[0,21]-avg[0,0])/2]))
    print('G means +/- sign starts',fmt(G[:,0].mean()),np.sum(G[:,0]>0),np.sum(G[:,0]<0))
    print('sensitivity by changed prefix gates')
    for j,lab in enumerate(('changed','same')):
        b=z['subset'][:,j].mean(0)
        print(lab,'fraction',abs(j-z['churn'].mean()),'switch mass',b[0,2],
              'conditional L,cap; prospective L F1',fmt(f1(b)[[I(k) for k in ('condL','condCap','L')]]))
    print('differential G,A prefix,lastR,lastA,O, singular count, total abs dG (uncapped)')
    for j,lab in enumerate(('given','forecast')):
        print(lab,'mean',fmt(z['parts'][:,j].mean(0)))
        print(lab,'mean absolute prefix values',fmt(z['magnitude'][:,j].mean(0)))
    print('P3 selection, contrast forecast by L and observed G, sign, A, G gap to L-selected, G sign replication')
    for j,k in enumerate(ARM_NAMES):
        print(k,fmt(pred[:,j].mean()),band(B@diff[:,j]),np.sum(diff[:,j]>0),band(B@obs[:,j,1]),
              band(B@(lift-diff[:,j])),fmt(sign(pred[:,j],diff[:,j]).mean()))
    print('oracle |G| best',band(B@np.max(abs(all_effect[:,:,0]),axis=1)))
    print('unselected |G| mean',band(B@np.mean(abs(all_effect[:,:,0]),axis=1)))
    print('P3 all 8 candidate G sign',band(B@sign(f['contrast'][:n,0],all_effect[:,:,0]).mean(1)))
    for k in (18,19,20): print('selected signed G via',METRICS[k],band(B@obs[:,0,k]))
    print('update controls. cosine, weight SSE / zero vs actual, mean norm ratio')
    for k,dz in enumerate([*f['steps'][:n].transpose(1,0,2),z['sib']]):
        dz0=z['delta']
        print(('d','plug','drift','single','sibling')[k],band(B@(unit(dz)*unit(dz0)).sum(1)),
              band(ratio(B@np.sum((dz-dz0)**2,axis=1),B@np.sum(dz0**2,axis=1))),fmt((norm(dz)/norm(dz0)).mean()))
    # Compare candidates by G contrast independent of the average prefix-level error.
    print('P3 all 8, unrescaled absolute-error / zero, SSE / zero')
    for j,k in enumerate(ARM_NAMES[:-1]):
        err=f['contrast'][:n,j]-all_effect[:,:,0]
        print(k,band(ratio(B@abs(err).mean(1),B@abs(all_effect[:,:,0]).mean(1))),
              band(ratio(B@(err**2).mean(1),B@(all_effect[:,:,0]**2).mean(1))))

def show(g,repeat=False):
    f=data(g,'forecast')
    z=data(g,'repeat' if repeat else 'live')
    print('\nGROUP',g,'shape',sz(g),'age',AGES[g],'repeat',repeat,'starts',len(z['ids']),z['ids'][[0,-1]],
          'calibration, test',f['config'][2:],'keys from',key(g,0,0),'through',key(g,len(z['ids'])-1,9))
    primary(f,z,g,repeat)
    if g==0 and not repeat:
        print('primary, per start. Model condF1 capF1 exanteF1 driftF1 trueG forecastG LselectedContrastG signSelected (zero-based candidate)')
        for i,m in enumerate(z['metrics']):
            v=f1(m)
            print(z['ids'][i],fmt([*v[[list(z['keys']).index(k) for k in ('condL','condCap','L','drift')]],
                 m[0,0],m[list(z['keys']).index('L'),0],selected(f,z)[0][i,0,0]]),*f['selection'][i,0])

if __name__=='__main__':
    for g in sys.argv[1:]: show(int(g[0]),g.endswith('r'))
