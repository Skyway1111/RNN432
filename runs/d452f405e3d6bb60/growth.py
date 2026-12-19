"""Before and after the first sign change of a weak input."""
from experiment import *

SENTINEL=512
EARLY=[0,16,32,64,96,128,160,192,256,384,512]


def next_step(t):
    return .04/np.sqrt(2)*min(1.,t/16384)*.01**(2*t/1048576)


def event(item,stage=1,arm_name='a0'):
    """Stop before evaluating even one batch past the first crossing."""
    j,p=int(item['j']),int(item['p'])
    cfg,w,stats=setup(item,{'Z':arm(1,arm_name)})
    cfg[0,7]=-1
    rg=suffix(item,stage)
    buf=np.empty((BLOCK,1,10))
    lib=build()
    for t in range(CUT,WARM,BLOCK):
        pos=rg.bit_generator.state
        xy=rg.standard_normal((BLOCK,2,BATCH))
        lib(tiny._kernel(),t,BLOCK,1,j,p,cfg,xy,w,stats,buf)
        if stats[0,11]:
            hit=int(stats[0,11])
            rg.bit_generator.state=pos
            rg.standard_normal((hit-t,2,BATCH))
            return dict(seed=item['seed'],t=hit,state=w[0],aux=stats[0],rng=json.dumps(rg.bit_generator.state))
    return dict(seed=item['seed'],t=WARM+1,state=w[0],aux=stats[0],rng=json.dumps(rg.bit_generator.state))


def forecast(item,evt,mode='full',site=0,limit=SENTINEL):
    """Frozen strong margin, small weak input. Gate on the strong unit is the only driving term."""
    t=int(evt['t'])
    j,p=int(item['j']),int(item['p']); k=1-j
    w,m,v=evt['state']
    a,b,c=-p*w[j],p*w[k],w[2+2*k+j]
    e=p*(w[8+k]-w[6+k])
    ma,mc=-p*m[j],m[2+2*k+j]
    va,vc=v[j],v[2+2*k+j]
    if t>WARM or b<=0 or e>=0 or a<=0: return limit
    g=np.log(2)/(2*np.pi*b)
    eg2=g*g+((-e)*(np.log(2)-.5)/(2*np.sqrt(2*np.pi)*b)-g*g)/BATCH
    if mode=='rest': ma=mc=0.
    if mode=='frozen': slope=c
    for h in range(limit):
        if a>=.01: return h
        lr=next_step(t+h)
        if mode=='drift':
            ma*=.9;mc*=.9
            va*=.999;vc*=.999
        else:
            f={0:1.,1:0.,2:1.,3:4.,4:.25}[site] if h<256 else 1.
            if mode=='frozen': c=slope
            ma=.9*ma-.1*g*c
            mc=.9*mc-.1*g*a*f
            va=.999*va+.001*eg2*c*c
            vc=.999*vc+.001*eg2*a*a*f*f
        correction=1/(1-.999**(t+h+1))
        a=(1-.001*lr)*a-lr*ma/((va*correction)**.5+1e-8)
        c=(1-.001*lr)*c-lr*mc/((vc*correction)**.5+1e-8)
        if a<0: return limit
    return limit
