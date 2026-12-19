"""Which signed forces reach shared R entries? Absolute growth vs between-arm contrast."""
import numpy as np
from scipy.special import ndtr,roots_legendre

from archive import SEEDS,gather
from force import density
from predict import NAMES
from report import PIVOT,cos,matrix,signs,sq
from spec import R,STEPS,T0,rate


def coefficients(n):
    # K+ and K- for the rank-one control. Split m,s at zero.
    v,w=roots_legendre(n)
    total=np.zeros(2)
    for lo,hi,positive in [(-11,0,False),(-11,0,True),(0,11,True)]:
        s=lo+(hi-lo)*(v[:,None]+1)/2
        lower=np.maximum(s,0) if positive else s
        upper=11 if positive else 0
        m=lower+(upper-lower)*(v+1)/2
        mass=(hi-lo)*(upper-lower)*(w[:,None]*w)/4
        h,l=ndtr(-m),ndtr(s)
        gate=np.where(s>=0,.5/l,np.where(m<=0,.5/h,1.))
        f=8*mass*density(m)*density(s)*l**7*h*l*gate/(h+l)
        total+=np.array([(f*(np.maximum(m,0)-np.maximum(s,0))).sum(),
                         (f*(np.minimum(m,0)-np.minimum(s,0))).sum()])
    return total


def summary(f,p,o):
    y=f['row'][:,0].astype(float)
    u=y[:,:16]
    r=y[:,R].reshape(-1,16,16)
    w=y[:,272:].reshape(-1,10,16)
    b,l,a=p['parts'].transpose(1,0,2)
    full=b+l+a
    d=p['d']
    phi=full[:,R]
    print('\nMechanism checks at 16384. R=0 control K+,K− quadrature m,s in [−11,11].')
    k=coefficients(96)
    print('coefficients',*k,'change doubling nodes',np.max(abs(k-coefficients(192))))
    sender=u*np.where(u>0,k[0],k[1])
    receiver=np.sign(u)*(w[:,8]-w[:,:8].mean(1))
    zero=(receiver[:,:,None]*sender[:,None,:]).reshape(len(d),-1)
    print('R=0 template vs actual F_R cosine/sign',cos(zero,phi).mean(),signs(zero,phi).mean())
    print('D=O·F_O=w·F_Lw+R·F_LR max discrepancies',
          np.max(abs(d-(a*y).sum(1))),np.max(abs(d-(l*y).sum(1))))
    amp=y*full
    recurrent=amp[:,R].reshape(-1,16,16)
    balance=amp[:,:16]+recurrent.sum(2)-recurrent.sum(1)-amp[:,272:].reshape(-1,10,16).sum(1)
    print('Gauge node-balance max',abs(balance).max())
    assert abs(balance).max()<1e-10
    native=p['tracker'][:,NAMES.index('rawN'),0]
    proj=p['tracker'][:,NAMES.index('rawT'),0]
    q=p['pre']
    for key,g in zip(('B','L','O','F'),(b,l,a,full)):
        print(key,'medians raw norm/P-scaled norm/initial work, mean D32 work',
              matrix([np.median(np.sqrt(sq(g))),np.median(np.sqrt(sq(q*g))),
                      np.median((q*g*full).sum(1)),np.mean((p['delta'][:,PIVOT]*g).sum(1))]))
    print('Mean F_R cosine vs B,L,N,T and B vs L')
    print(matrix([*(cos(phi,z).mean() for z in (b[:,R],l[:,R],native,proj)),cos(b[:,R],l[:,R]).mean()]))
    print('B,L signs agree; median ||F_R||/||native descent||',signs(b[:,R],l[:,R]).mean(),
          np.median(np.sqrt(sq(phi)/sq(native))))
    prev=np.linalg.svd(phi.reshape(-1,16,16),compute_uv=False)
    print('Fraction F_R energy first singular direction, mean',np.mean(prev[:,0]**2/sq(prev)))
    scale=.1*rate(T0)*q[:,R]
    for name in ('analytic2','analyticHalf','directMC','diagonal','adam','frozen'):
        tracker=p['tracker'][:,NAMES.index(name)]
        credit=tracker[:,PIVOT]*tracker[:,0]/scale
        overlaps=[]
        for k,direction in enumerate((1,-1)):
            other=np.argsort(credit*direction,axis=1)[:,:16]
            overlaps.append(np.take_along_axis(p['masks'][:,k],other,axis=1).sum(1).mean())
        print('Selection overlap of 16, bottom and top',name,matrix(overlaps))
    model=p['tracker'][:,0,PIVOT]
    observed=o['w'][:,7,PIVOT,R].astype(float)-o['w'][:,0,PIVOT,R]
    for label,pred in [('forecast',model),('direct',p['tracker'][:,5,PIVOT]),
                       ('natural',p['tracker'][:,NAMES.index('natural'),PIVOT]),
                       ('weight',r.reshape(len(d),-1))]:
        top=np.argsort(-abs(pred),axis=1)[:,:16]
        actual_top=np.argsort(np.argsort(-abs(observed),axis=1),axis=1)<16
        loc=np.take_along_axis(actual_top,top,axis=1)
        energy=np.take_along_axis(observed**2,top,axis=1).sum(1)/sq(observed)
        print('Top16 actual displacement overlap and squared-motion share',label,
              matrix([loc.sum(1).mean(),energy.mean()]))
    print('First start strongest 16 predicted +32 motions. Zero-based receiver then sender.')
    print('i j R0 partialB partialL F_R  predN−T  actualN−T  N−start  |N|−|T|')
    actual=o['w'][0,:8,PIVOT,R].astype(float)
    delta=p['delta'][0,PIVOT,R]
    for j in np.argsort(-abs(delta))[:16]:
        start=y[0,16+j]
        print(j//16,j%16,matrix([start,b[0,16+j],l[0,16+j],phi[0,j],delta[j],
              actual[7,j]-actual[0,j],actual[7,j]-start,abs(actual[7,j])-abs(actual[0,j])]))
    print('Largest predicted event per start. First index receiver, second sender.')
    for i,seed in enumerate(SEEDS[:len(d)]):
        pred=p['delta'][i,PIVOT,R]
        j=np.argmax(abs(pred))
        diff=o['w'][i,7,:,16+j].astype(float)-o['w'][i,0,:,16+j]
        print(seed,j//16,j%16,matrix([pred[j],diff[PIVOT],diff[-1]]))


if __name__=='__main__':
    import sys
    from spec import load
    if 'dev' in sys.argv:
        summary(*[{k:v[None] for k,v in load(stage,972980).items()} for stage in ('fork','pred','out')])
    else:
        summary(*map(gather,('fork','pred','out')))
