"""Forecast standardized edge credit and motion on restoring unedited training."""
from common import *
from force import design,fields
from score import ARMS,AFTER,MORE
from pack import load,write,TOTAL
from study import rho,Draw
from scipy.special import ndtr
import sys,time

N,T0,K = 4096,32768,1024
X,INC = design(N,1711040)
HIT = INC>0
PRIOR = np.maximum.accumulate(np.column_stack((np.zeros(N),X[:,:8])),1)
SMALL = HIT & (ndtr(-X[:,:9])>=.5*ndtr(-PRIOR))
PARTS = ['total','record','nonrecord','small','large']
CHOICES = np.array([np.ones_like(HIT),HIT,~HIT,SMALL,HIT&~SMALL])
NAMES = [*PARTS,'inertia','momentum','strength','scaled','opportunity','smaller','bigger','record pressure','nonrecord pressure','q']
RATIO = np.arange(1,K+1)[:,None,None,None]
FIRST,SECOND = .9**RATIO,.999**RATIO
WEIGHT = RATES[T0:T0+K,None,None,None].astype(float)


def forecast(w,m,v,ix):
    w = w.astype(float)
    a,r,o = unpack(w)
    j,I = ix[0],ix[1:4]
    h,u,_ = fields(w,X)
    h0 = h[:,:,j]
    g = h0[...,None]*u[:,:,I]
    # Integrate each block's sum over t, then second moment for a batch of 1024.
    z = np.stack([np.einsum('nt,nti->ni',c,g) for c in CHOICES])
    mu = z.mean(1)
    square = mu**2+z.var(1)/1024
    rms = np.sqrt((h**2).mean((0,1))).clip(min=1e-30)
    gscale = (square[0]+1e-30)**.5
    b = h@r[I].T
    p = np.where(a[I]==0,(b>0).astype(float),ndtr(b/abs(a[I]).clip(min=1e-30)))
    q = (h0>0)[...,None]*p
    sm = (q*SMALL[...,None]).sum((0,1))/N
    big = (q*(HIT&~SMALL)[...,None]).sum((0,1))/N
    raw = -r[I,j]
    extra = np.stack([m/(np.sqrt(v)+1e-8),raw,raw*rms[j]/rms[I],sm+big,sm,big,
                      mu[1]/gscale,mu[2]/gscale,o[:8].std(0)[I]*a[j].clip(min=0)*raw.clip(min=0)/np.linalg.norm(a*o[:8].std(0))])
    return mu,square,extra


def estimates(m,v,mu,second,raw):
    # shape: n x part x 3. Inertia sets new gradients to zero.
    mu,second = [np.pad(q,((0,0),(0,1),(0,0))) for q in (mu,second)]
    response = []
    for start in range(0,len(m),32):
        b = slice(start,start+32)
        mt = FIRST*m[None,b,None]+(1-FIRST)*mu[None,b]
        vt = SECOND*v[None,b,None]+(1-SECOND)*second[None,b]
        # Bias factors round to 1 at this clock in FP32.
        response.append((WEIGHT*(mt/(np.sqrt(vt)+1.e-8)-.001*raw[None,b,None])).sum(0))
    return np.concatenate(response)


def compute(w,mo,sites):
    m,v = mo.astype(float).transpose(1,0,2)
    rows = [forecast(x,a,b,ix) for x,a,b,ix in zip(w,m,v,sites)]
    mu,second,extra = map(np.stack, zip(*rows))
    changes = estimates(m,v,mu,second,extra[:,1])
    forecasts = np.concatenate((changes,extra),1)
    assert forecasts.shape==(len(w),len(NAMES),3) and np.isfinite(forecasts).all()
    return forecasts


def selected(s,sites):
    indices = 16+16*sites[:,1:4]+sites[:,:1]
    return np.take_along_axis(s[:,:,1:],indices[:,None,None],axis=-1)


def check():
    d = load(HERE/'calibration.npz')
    s = d['state']
    rows = d['sites']
    v = selected(s[:,None],rows)[:,0]
    now = time.process_time()
    p = compute(s[:,0],v,rows)
    print('Reopen test on archive 64',digest(p),'CPU',time.process_time()-now)
    np.testing.assert_allclose(p[:,NAMES.index('strength')],-selected(np.stack((s[:,0],s[:,0]),1)[:,None],rows)[:,0,0])
    np.testing.assert_allclose(p[:,NAMES.index('opportunity')],p[:,NAMES.index('smaller')]+p[:,NAMES.index('bigger')])
    assert (p[:,-1]>=0).all()
    assert np.max(abs(p[:,5]))<.25


def freeze():
    take = [ARMS.index(a) for a in AFTER]
    ids = load(HERE/'pred.npz',['sites'])['sites']
    ys,states = [],[]
    for i in range(0,TOTAL,64):
        t = time.process_time()
        s = load(CACHE/f'active_{F+i}.npz',['state'])['state'][:,take]
        loc = ids[i:i+64]
        mo = selected(s,loc)
        z = compute(s[:,:,0].reshape(-1,432),mo.reshape(-1,2,3),np.repeat(loc,len(AFTER),axis=0))
        ys.append(z.reshape(64,len(AFTER),len(NAMES),3))
        states.append(mo)
        print(F+i,'block',digest(z),'CPU',round(time.process_time()-t,3))
    pred,mom = np.concatenate(ys),np.concatenate(states)
    print('All frozen release predictions and moments',digest(pred,mom))
    write('reopen',dict(pred=pred,mom=mom),True)
    print('Projected inhibition one block, means',*NAMES)
    for a,q in zip(AFTER,pred.transpose(1,0,2,3)):
        print(a,*q.mean((0,2)).round(6))


def report():
    d = load(HERE/'reopen.npz')
    src = load(HERE/'active.npz',['values'])
    late = load(HERE/'release.npz',['values'])
    q = d['pred']
    a = -src['values'][:,[ARMS.index(x) for x in AFTER],-1].astype(float)
    np.testing.assert_array_equal(a,q[:,:,NAMES.index('strength')])
    y = -late['values'][:,:len(AFTER)].astype(float)-a[:,:,None]
    b = Draw(len(q))
    print('Reopen t32768, frozen moves and rank predictions for −R, averaging over 3 edges after comparison. Forecast names',*NAMES)
    for k,arm in enumerate(AFTER):
        z = q[:,k]
        print(arm,'average forecasts',*z.mean((0,2)).round(7))
        for i,t in enumerate(MORE):
            actual = y[:,k,i]
            print(t,'average actual',actual.mean().round(6),'rho',*[round(float(rho(p,actual)),5) for p in z.transpose(1,0,2)])
            if i==0:
                print('sign with ties .5',*(.5+.5*(np.sign(z)*np.sign(actual[:,None])).mean((0,2))).round(5))
                print('MSE/zero',*(((z[:,:6]-actual[:,None])**2).mean((0,2))/(actual**2).mean()).round(5))
                b.mean(arm+' observed inhibitory move',actual.mean(1))
                b.mean(arm+' frozen minus realized', (z[:,0]-actual).mean(1))
                b.mean(arm+' sign record minus nonrecord',(.5*(np.sign(z[:,1])-np.sign(z[:,2]))*np.sign(actual)).mean(1))
                b.mean(arm+' small minus large coactive',(z[:,10]-z[:,11]).mean(1))
                b.mean(arm+' record impulse',z[:,12].mean(1))
                b.mean(arm+' nonrecord impulse',z[:,13].mean(1))
    r,s = AFTER.index('R'),AFTER.index('S')
    for i,t in enumerate(MORE):
        b.mean('R−S recovery at '+str(t),(y[:,r,i]-y[:,s,i]).mean(1))


if __name__=='__main__':
    dict(check=check,freeze=freeze,report=report)[sys.argv[1]]()

