"""Post-hoc check of the fixed-curvature approximation with known minibatches."""
import csv
import time
import numpy as np
from scipy.special import softmax, ndtri
from scipy.stats import qmc
from az import response
import cross
from coupled import force
from design import permute
from pulse import B,D,N,T,ROOT,CACHE,data,read,seed,kernel,waves
from score import Study,fmt
from switches import directional_logits

AGE = 4096
CODES = ('initial','large','mean','shift','actual')


def stiffness(b,Q,rows):
    x = np.vstack([batch[0].numpy() for batch in rows]).astype(float)
    logits,deriv = directional_logits(b['root'][0],x,b['s']*Q.T)
    p = softmax(logits,axis=1)
    deriv -= (p*deriv).sum(-1,keepdims=True)
    return (p*deriv**2).sum(-1).reshape(len(deriv),T,B).mean(2)


def response_check(b,q,order,add,G,curv):
    w,m,_ = b['root']
    pos = (w/b['s'])@q
    z = 0.
    u = (m*b['s'])@q
    g = G@q
    if order is None:
        indices = np.tile(np.arange(T),(2,1))
        r = np.outer((1,-1),add@q)
    else:
        indices = np.stack([permute(order),permute(-order)])
        r = np.zeros_like(indices)
    for k,eta in enumerate(response.rates(D,AGE,T)):
        idx = indices[:,k]
        u = .9*u+.1*(g[idx]+r[:,k]+curv[:,idx]*z)
        z = z-eta*(u/(1-.9**(AGE+k+1))+.001*(pos+z))
    return (z[:,0]-z[:,1])*.5


def independent(b,i,out):
    x = ndtri(qmc.Sobol(N,scramble=True,seed=1906202 if i>=0 else 1918930).random_base2(14))
    # Independent integration of the same operator, without the uniform rival.
    H = np.zeros((len(b['s']),len(b['s'])))
    from az import field
    model = field.unpack(b['root'][0],D,N)
    for rows in np.split(x,len(x)//512):
        p,J = response.jacobian(model,rows)
        J -= np.einsum('ij,ijk->ik',p,J)[:,None,:]
        M = (J*np.sqrt(p[:,:,None])).reshape(-1,H.shape[1])
        H += M.T@M
    val,V = response.modes(H/len(x),b['s'])
    q = b['V'][:,0]
    out['cosQ'] = abs(q@V[:,0])
    out['ratio'] = val[0]/b['val'][0]
    out['match'] = float(waves(kernel(val[0],AGE))[0]==waves(kernel(b['val'][0],AGE))[0])
    a,s = b['radius'],b['s']
    g0,gp,gm = np.stack([force(b['root'][0]+y*s*q,x) for y in (0.,a,-a)])*s@b['V']
    e = ((gp+gm-2*g0)/(2*a*a))[1:]
    h = b['even'][1:]
    out['cosB'] = e@h/(np.linalg.norm(e)*np.linalg.norm(h))
    out['ratioB'] = np.linalg.norm(e)/np.linalg.norm(h)
    return H/len(x)*s*s[:,None]


def audit(i,truth,geometry=True):
    b,p,r,d = (read(k,i,AGE) for k in ('bank','pred','trial','cross'))
    Q = d['Q']
    out = dict(seed=seed(i,0))
    if geometry:
        H2 = independent(b,i,out)
        large = np.diag(Q.T@H2@Q)
    else:
        large = d['lam']
    for stream in (2,7):
        selected = ('FP','FQ','Fsmall','FA','FN') if stream==2 else ('S00','S10','N00','N01','N10','N11')
        samples = data(i,2,T) if stream==2 else cross.rows(i)
        L = stiffness(b,Q,samples)
        G = b['G'] if stream==2 else d['G']
        for arm in selected:
            if stream==2:
                j = 0
                order,add = p.get(arm+'order'),p.get(arm+'dose')
                y = ((r[arm][0,T-1]-r[arm][1,T-1])/b['s'])@Q[:,0]/2
                original = p[arm+'y'][-1]
            else:
                j = int(arm[1])
                order,add = cross.args(d,arm)
                y = float(truth[arm+'.y'+str(j)])
                original = float(truth[arm+'.p'+str(j)])
            l = L[j]
            q = Q[:,j]
            curv = np.array([np.full(T,d['lam'][j]),np.full(T,large[j]),np.full(T,l.mean()),np.roll(l,1),l])
            preds = response_check(b,q,order,add,G,curv)
            np.testing.assert_allclose(preds[0],original,atol=2e-12)
            out[arm+'.y']=y
            out[arm+'.cv']=l.std()/l.mean()
            out.update({arm+'.'+code:value for code,value in zip(CODES,preds)})
    return out


def run(lo=0,hi=128,geometry=True):
    t=time.process_time()
    raw = ROOT/'cross.tsv' if lo>=0 else CACHE/f'cross_{lo}_{hi}.tsv'
    with raw.open() as f:
        truth={int(r['seed']):r for r in csv.DictReader(f,delimiter='\t')}
    rows=[]
    for i in range(lo,hi):
        rows.append(audit(i,truth[seed(i,0)],geometry))
        if i==lo or (i+1)%16==0:
            print('curvature through',i,'CPU s',time.process_time()-t,flush=True)
    dest = ROOT/'curvature.tsv' if (lo,hi)==(0,128) else CACHE/f'curvature_{lo}_{hi}.tsv'
    with dest.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    s=Study(rows)
    if geometry:
        for key in ('cosQ','ratio','match','cosB','ratioB'):
            print(key,fmt(s.avg(key)),'range',min(s.d[key]),max(s.d[key]))
    with np.errstate(divide='ignore',invalid='ignore'):
        for name in ('FP','FQ','Fsmall','FA','FN','S00','S10','N00','N01','N10','N11'):
            y = s.d[name+'.y']
            print(name,'batch lambda CV',fmt(s.avg(name+'.cv')))
            for code in CODES:
                if code=='large' and not geometry:
                    continue
                pred = s.d[name+'.'+code]
                print(code,'RMSE',fmt(np.sqrt(s.avg((pred-y)**2))),'correlation',fmt(s.corr(pred,y)))
            for rival in ('initial','mean','shift'):
                err = lambda code:(s.d[name+'.'+code]-y)**2
                print('known t / '+rival+' MSE',fmt(s.avg(err('actual'))/s.avg(err(rival))))
    print('curvature CPU s',time.process_time()-t)
