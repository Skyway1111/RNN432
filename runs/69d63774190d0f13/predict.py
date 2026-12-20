"""Independent, no-suffix forecast of the first 128 steps."""
import sys
from time import monotonic
from scipy.special import expit, logsumexp
from spec import *

FIELDS=('near','far_energy','excluded','mistake','right','mean_gap','p9_low',
        'gH','gI','gOther','gNear','gFar','gWin','gExcl','gStrong','gPenult',
        'threshold_rms','open_I','I_active','H_active','record_min','gmin','frac_ties',
        'v9','vold','a','c')
PRED=('native','stale_v','reset','raw','sign','I0','frozen_m','omit_gI','H_rate','dilute')

def one(state,i,dev,age):
    w,m,v=state.astype(float)
    j,s=address(w)
    a,r,o=split(w)
    key=DEV+200+i if dev else START+2000+i
    rng=np.random.default_rng(key)
    rows=[]
    for _ in range(16):
        x=rng.standard_normal((16384,10))
        h=np.maximum(0,x[:,:1]*a)
        for t in range(1,9):
            h=np.maximum(0,h@r.T+x[:,t,None]*a)
        u=h@r.T
        h=np.maximum(0,u+x[:,9,None]*a)
        z=h@o.T
        delta=x[:,9]-x[:,:9].max(1)
        H=delta>0
        I=(x[:,:9]>x[:,9,None]).sum(1)==1
        y=x.argsort(axis=1,kind='stable')[:,-2]
        pred=z.argmax(1)
        E=pred!=9
        f=delta>.10
        L=z[:,:9].mean(1)-z[:,9]
        p=expit(z[:,9]-logsumexp(z[:,:9],axis=1))
        g=(p-I)*h[:,j]
        gH=g*H
        gK=g*(~H)
        strength=H & (z.argmin(1)==9)
        trueT=np.maximum(0,x[:,:9].max(1))
        Tie=delta==0
        A=x.argmax(1)==8
        fields=[gH*(~f), L**2*f, gH*E, H*E*(pred!=y),H*(pred==y),gH*delta,
                gH*(p<.01),gH,g*I,gK*(~I),gH*(~f),gH*f,gH*(~E),gH*E,gH*strength,
                g*A,(u[:,j]/a[j]+trueT)**2,I*(h[:,j]>0),I,H*(h[:,j]>0),strength,
                H*L**2,Tie,H,H*(~E),g,g**2,gK,gK**2]
        rows.append(np.array([q.mean() for q in fields]))
    z=np.mean(rows,0)
    H,win,gn,gn2,gk,gk2=z[-6:]
    old=o[:9,j].mean()
    c=old-o[9,j]
    V=v[416+j]
    vo=v[272:416].reshape(9,16)[:,j].mean()
    stats=np.r_[z[:23],np.sqrt(V),np.sqrt(vo),a[j],c]
    stats[[0,2,5,6]]/=z[7] if z[7]>0 else np.nan
    stats[1]/=z[21] if z[21]>0 else np.nan
    stats[3:5]/=H
    stats[16]=np.sqrt(stats[16])
    stats[17]/=z[18]
    stats[19:21]/=H
    stats[21]=z[14]/z[7] if z[7]>0 else np.nan
    return stats,[gn,gn2,gk,gk2,m[416+j],V,o[9,j],a[j],vo,z[7],z[8],H,win]

def forecast(x,age,T=128):
    gn,gn2,gk,gk2,m,v,w,a,vo,h,i,H,win=x.T
    mu=np.stack((gn,gk),1)
    sq=mu**2+(np.stack((gn2,gk2),1)-mu**2)/B
    clock=np.arange(1,T+1)
    lr=rate(age+clock-1)
    def predict(target=mu,second=sq,m0=m,v0=v,frozen=False):
        mm=m0[:,None,None]*.9**clock+target[:,:,None]*(1-.9**clock)
        vv=v0[:,None,None]*.999**clock+second[:,:,None]*(1-.999**clock)
        norm=v0[:,None,None] if frozen else vv
        diff=mm/(np.sqrt(norm)+1e-8)
        # In both arms decay acts on all earlier updates. The common initial weight cancels.
        beta=np.cumprod((1-lr*.001)[::-1])[::-1]
        return a*((diff[:,0]-diff[:,1])@(lr*beta/(1-lr*.001)))
    old=lr.sum()*a
    dummy=np.zeros_like(m)
    return np.stack([predict(),predict(frozen=True),predict(m0=dummy,v0=dummy),
                     old*h,old*(np.sign(gn)-np.sign(gk)),old*h/(np.sqrt(v)+1e-8),
                     dummy,predict(target=mu-i[:,None]),old*np.sqrt(H),
                     predict(v0=vo,frozen=True)],1)

def run(dev=False,age=131072):
    tic=monotonic()
    n=12 if dev else N
    blocks=range(1 if dev else N//GROUP)
    tag='dev' if dev else 'base'
    s=np.concatenate([read(f'{tag}{k}_{age}')['s'] for k in blocks])[:n]
    out=[]
    for i,state in enumerate(s):
        out.append(one(state,i,dev,age))
        if i%32==31:
            print('forecast computed',i+1,monotonic()-tic)
    stats,x=map(np.stack,zip(*out))
    pred=forecast(x,age)
    assert np.isfinite(pred).all()
    if dev:
        high=address(s[:,0].astype(float))[1]>=100
        print('dev projected direct N-K differences among high')
        print(np.c_[stats[high][:,[0,1,7,8]],pred[high,:3]])
    save(('dev' if dev else '')+f'forecast{age}',stats=stats,x=x,pred=pred)
    print('forecast elapsed',monotonic()-tic)

if __name__=='__main__':
    run(sys.argv[1]=='dev',int(sys.argv[2]) if len(sys.argv)>2 else 131072)
