"""Analytic exposure of both adjacent rank competitions."""
import numpy as np
from scipy.special import ndtr
from scipy.sparse import csr_matrix

def roles(tab):
    i,j,k=tab[:,10:13].astype(int).T
    h=np.arange(len(i))
    f=ndtr(tab[:,17])
    alpha,beta=[(f-ndtr(tab[h,g]))/tab[:,16] for g in [i,j]]
    size=np.c_[1-beta,beta-alpha,alpha]
    M,Q,T=np.c_[i,i,k],np.c_[j,k,i],np.c_[k,j,j]
    return alpha,beta,size,M,Q,T

def exposure(a,b,p):
    r=a/b
    def inverse(x,t):
        return x*(1-x**(t-1))/(t-1)
    def slope(x,t):
        return (1-x**(t+1))/(t+1)
    upper=np.c_[(1-b)*r**p,b*inverse(r,p),a/(p+1)]
    lower=np.c_[inverse(b,p*2),b*slope(r,p*2),a*r**(2*p)]
    return upper,lower

def design(tab,wt,p=5.,terms=(1,1,1,1,1,1)):
    a,b,size,M,Q,T=roles(tab)
    upper,lower=exposure(a,b,p)
    t=[]
    def add(group,feature,n,mu,s):
        if s<=0:return
        val=feature.ravel()
        fid=group.ravel()
        index=np.arange(100)
        mask=index%11!=0
        if n==90:
            remap=np.zeros(100,int)
            remap[mask]=np.arange(90)
            fid=remap[fid]
        t.append((fid,s*val,n,s*mu/n))
    add(Q,size,10,1,terms[0])
    add(M,size,10,1,terms[1])
    add(10*M+Q,size,90,1,terms[2])
    add(10*Q+T,size,90,1,terms[3])
    add(10*M+Q,upper,90,1/(p+1),terms[4])
    add(10*Q+T,lower,90,1/(p+1),terms[5])
    if len(terms)>6:
        add(10*M+Q,lower,90,1/(p+1),terms[6])
        add(10*Q+T,upper,90,1/(p+1),terms[7])
        add(10*M+T,size,90,1,terms[8])
        add(Q,upper,10,1/(p+1),terms[9])
        add(Q,lower,10,1/(p+1),terms[10])
    ids,data,n,target=zip(*t)
    indices=(np.stack(ids,1)+np.cumsum([0,*n[:-1]])).ravel()
    A=csr_matrix((np.stack(data,1).ravel(),indices,np.arange(size.size+1)*len(t)),
                 shape=(size.size,sum(n)))
    mean=np.repeat(target,n)
    w0=np.repeat(wt,3)
    return A,mean,w0,size,upper,lower

def adjust(tab,wt,p=5.,terms=(1,1,1,1,1,1),reg=1.,noise=.3,prior=.0):
    A,m,w0,size,upper,lower=design(tab,wt,p,terms)
    norm=np.sqrt(upper**2+lower**2+noise**2*size**2+prior**2).ravel()
    C=A.multiply(1/norm[:,None]).tocsr()
    # solve for normalized adjustment by regularized least squares
    from scipy.sparse.linalg import lsmr
    g=lsmr(C.T,m-A.T@w0,damp=reg,atol=1e-6,btol=1e-6,maxiter=100)[0]
    w=np.clip(w0+g/norm,0,3*w0).reshape(size.shape)
    return w/(w*size).sum()

def calibrate(tab,wt,terms):
    t=tab.copy()
    t[:,18:21]=adjust(tab,wt,terms=terms)
    t[:,-1]=(t[:,18:21]*roles(tab)[2]).sum(1)
    return t
