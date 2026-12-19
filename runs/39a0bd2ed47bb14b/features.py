"""Development and forward-only features at a landmark."""
import numpy as np
from scipy.stats import rankdata,spearmanr
from common import *
from force import fields,design


def path(w):
    a,r,o = unpack(w)
    s = o[:8].std(0)
    return (s[:,None]*(-r).clip(min=0)*a.clip(min=0))/max(np.linalg.norm(s*a),1e-30)


def extract(w,x,inc,w0=None):
    a,r,o = unpack(w)
    h,u,acc = fields(w,x)
    s = o[:8].std(0)
    base = np.linalg.norm(s*a)
    norm = np.linalg.norm
    v = h.reshape(-1,16)
    d = inc.ravel()
    rms = norm(v,axis=0)/np.sqrt(len(v))
    safe = rms.clip(min=1e-20)
    cos = (d@v)/norm(d)/np.sqrt(len(v))/safe
    purity = norm(v[d>0],axis=0)/(norm(v,axis=0).clip(min=1e-20))
    j = int(np.where(a>0,cos,-1).argmax())
    # Normalize a fixed sender, each receiver and each edge under h -> D h.
    ach = a[j]*s/base
    Q = path(w)[:,j]
    frac = (-r[:,j]).clip(min=0)*rms[j]/safe
    risk = abs(a)*s/base
    g = u*h[:,:,j:j+1]
    e = (g*g).sum((0,1))
    mult = 32/np.sqrt(len(x))/np.sqrt(e.clip(min=1e-30))
    g1 = g*(inc>0)[...,None]
    G = g.sum((0,1))*mult
    R = g1.sum((0,1))*mult
    C = G-R
    p = (g!=0).mean((0,1))
    e1 = ((g1*g1).sum((0,1))/e.clip(min=1e-30)).clip(max=1)
    # c is change of a recurrent edge giving one receiver RMS per sender RMS.
    c = rms/safe[j]
    # Direct pressure on gates that would still be open after two extra RMS.
    h2 = np.empty_like(h)
    h2[:,:-1] = h[:,1:]
    h2[:,-1] = (h[:,-1]@r.T+x[:,9:]*a).clip(min=0)
    survive = h2>2*c*h[:,:,j:j+1]
    g2 = g*survive
    Z = (g2*(inc>0)[...,None]).sum((0,1))*(32/np.sqrt(len(x)))/np.sqrt((g2*g2).sum((0,1)).clip(min=1e-30))
    act = rms*s/base
    # Weight demand by receiver's readout scale and positive sender selectivity.
    pred = (Q + c*ach*np.maximum(0,R).clip(max=3))
    rate = (Q + c*ach*np.tanh(np.maximum(0,R))) * (frac/(.25+frac))
    # Keep candidate self-loop out of the three-edge intervention.
    pre = path(w0)[:,j] if w0 is not None else Q*0
    V = dict(q=Q,frac=frac,score=pred,rate=rate,g=G,r=R,c=C,e=e1,p=p,s=s,act=act,
             risk=risk,z=Z,amp=c*ach,pre=pre,norm=c,weight=-r[:,j],neg=-a*s/base)
    scalar = dict(j=j,cos=cos[j],prop=purity[j],input=a[j],A=select(w).gain,
                  acc=acc,pol=polarity(w),all=norm(Q),q2=norm(path(w)),
                  eg=norm(Q*risk),score=norm(pred),rate=norm(rate),frac=norm(np.minimum(frac,10)),
                  concentration=norm(act*frac.clip(max=20)),z=norm(Z.clip(min=0)*Q))
    return scalar, V, cos


def dev():
    ws = previous()
    x,d = design(8192,PILOT+20)
    Y = np.stack([old(ws[:,t]) for t in [7,15]],1)
    for t in (1,2,3):
        data = [extract(w,x,d,v) for v,w in ws[:,t-1:t+1]]
        key = list(data[0][0])
        A = np.array([list(s.values()) for s,v,c in data])
        print('t',4096*(t+1),'all and 90+% incidence, top 13 and top 6 means, A>10, rho')
        for k in key[1:]:
            a = A[:,key.index(k)]
            ids = np.argsort(-a)
            co = np.array([spearmanr(a,z)[0] for z in Y.T])
            print(k,'%.3g %.3g'%(np.median(a),np.quantile(a,.9)),
                  *np.log1p(Y[ids[:13]]).mean(0).round(2),*np.log1p(Y[ids[:6]]).mean(0).round(2),
                  *(Y[ids[:13]]>10).sum(0),*co.round(2))
        if t==2:
            print('cut: all cases')
            print('id A32 A64 j j32 j64',*key[1:])
            for i,v in enumerate(A):
                print(i,*Y[i].round(3),int(v[0]),select(ws[i,7]).j,select(ws[i,15]).j,*v[1:].round(3))
        print('edge rankings within record-selected source j. sqrt(sum selected strength² / all strength²), log1p grow mean. TP site')
        for name in list(data[0][1]):
            rows = []
            for i,(s,v,_) in enumerate(data):
                j = s['j']
                rank = np.where(np.arange(16)==j,-np.inf,v[name]).argsort()[::-1][:3]
                n = path(ws[i,7])
                r = n[rank,j]
                a = np.log1p(r).mean()
                b = np.log1p(v['q'][rank]).mean()
                rows.append([(n*n).sum(),r@r,a,a-b,np.mean((v['q'][rank] < .5)&(r>1))])
            rows = np.array(rows)
            print(name,'%.3f'%np.sqrt(rows[:,1].sum()/rows[:,0].sum()),*rows[:,2:].mean(0).round(3))
        if t==2:
            print('event details')
            for i,(s,v,_) in enumerate(data):
                j = s['j']
                if max(Y[i])<3 and s['all']<1:continue
                print(i,j,'current and future paths plus forecast')
                for k in np.argsort(-np.maximum(v['q'],path(ws[i,7])[:,j]))[:4]:
                    print(k,*np.round([v['q'][k],path(ws[i,7])[k,j],path(ws[i,15])[k,j]],2),
                        *('%s=%.2f'%(z,v[z][k]) for z in ['frac','r','c','amp','rate','score','pre','neg']))

if __name__=='__main__':
    dev()
