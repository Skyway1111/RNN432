"""Predict branch contrasts with current Adam moments, no training stream."""
from adam_trial import *
from scipy.stats import qmc
from scipy.special import ndtri
from pathlib import Path

def panels(seed=863600,k=12):
    for j in range(max(times)):
        x=ndtri(qmc.Sobol(10,scramble=True,seed=seed+j).random_base2(k))
        y,N=corrections(x)
        yield x,(N[:,None]-y).transpose(1,0,2).copy()

def grad(weights,panel):
    x,target=panel
    a=weights[:,:16]
    r=weights[:,16:272].reshape(-1,16,16)
    o=weights[:,272:].reshape(-1,10,16)
    h=[np.zeros((len(weights),len(x),16))]
    for t in x.T:
        h.append(np.maximum(h[-1]@r.swapaxes(1,2)+t[None,:,None]*a[:,None],0))
    p=softmax(h[-1]@o.swapaxes(1,2),2)
    delta=p-target
    go=delta.swapaxes(1,2)@h[-1]
    gr=np.zeros_like(r)
    ga=np.zeros_like(a)
    back=delta@o
    for j in range(9,-1,-1):
        back*=h[j+1]>0
        ga+=x[:,j].copy()@back
        if j:
            gr+=back.swapaxes(1,2)@h[j]
            back=back@r
    return np.concatenate([ga,gr.reshape(-1,256),go.reshape(-1,160)],1)/len(x)

def dynamic(weights,design,check=False):
    base,m,v=weights
    w=np.tile(base,(narm,1))
    out=[]
    for i,p in enumerate(design,4097):
        g=grad(w,p)
        if check and i in (4097,4103):
            for k,row in enumerate(w):
                x,targets=p
                parts=field.unpack(row,16,10)
                h,prob=field.states(parts,x)
                ref=field.minibatch(parts,x,h,prob-targets[k])[0]
                np.testing.assert_allclose(g[k],ref,atol=1e-11,rtol=1e-11)
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        lr=.01*((i-1)/16384*.01**(2*(i-1)/2**20))
        step=-lr*m/(1-.9**i)/(np.sqrt(v/(1-.999**i))+1e-8)
        w=w*(1-.001*lr)+step
        if i-4096 in times:out.append(w-base)
    return np.stack(out)

def pilot_field():
    tic=process_time()
    for i in [0,1]:
        actual=trial((i,initialize(i)))
        for k in [11,12]:
            if i==0:pass
            before=process_time()
            if i==0:
                if k==11:bank={}
                bank[k]=list(panels(863600,k))
            print('design',k,process_time()-before)
            before=process_time()
            pred=dynamic(payload(i)['state'],bank[k],i==0 and k==11)
            print('seed',i,'cost',process_time()-before,'elapsed',process_time()-tic)
            for t,x,y in zip(times,pred,actual):
                u=x[1:]-x[:1];v=y[1:]-y[:1]
                cos=np.sum(u*v,1)/np.linalg.norm(u,axis=1)/np.linalg.norm(v,axis=1)
                err=np.sum((u-v)**2,1)/np.sum(v*v,1)
                print(t,'cos',cos.round(3),'err',err.round(3))
    print('total',process_time()-tic)

if __name__=='__main__':pilot_field()
