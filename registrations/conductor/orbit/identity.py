"""Can we identify where a reflected maximum has the largest effect?"""
from ages import *
from scipy.special import ndtr
from functools import cache
def rules(w):
    a,r,o=w
    gamma,h=impulse.pulse(w)
    err=np.mean((gamma-1)**2,1)
    output=(o[:-1].mean(0)-o[-1])*abs(a)
    norm=np.linalg.norm(r,axis=1)/abs(a)
    power=np.abs(r)*np.sqrt(np.mean(h*h,axis=0))
    choose=lambda z:np.argmax(np.where(a>0,z,-np.inf))
    result=np.array([err.argmin(),choose(-err),output.argmax(),choose(output),a.argmax(),(-np.diag(r)).argmax(),choose(-norm)])
    source=power.argmax(1)
    return np.stack([result,source[result],np.argmax(abs(r),1)[result],np.argmax(abs(r)*abs(a),1)[result],
        np.argmax(abs(r)*np.mean(h,0),1)[result],np.argmax(abs(r)*h[0],1)[result]],1)
def score(w,x):
    a,r,o=w
    new=gm.reflect(x)[0]
    H=field.states(w,x)[0]
    H1=field.states(w,new)[0]
    v=H1[-2]-H[-2]
    T=H[:-1]@(-r.T/a)
    m=impulse.leaders(x)
    M=(m.second+m.gap)[:,:,None]
    err=np.mean((T-M)**2,(0,1))
    prob=np.mean(abs(ndtr(-T)-ndtr(-M)),(0,1))
    y=np.maximum(0.,x.T[:,:,None]-M)
    err2=np.mean((H[1:]/abs(a)-y)**2,(0,1))
    c=np.array([np.argmin(err),np.argmin(prob),np.argmin(np.where(a>0,err2,np.inf))])
    q=np.abs(r)*np.sqrt(np.mean(v*v,0))
    j=q.argmax(1)
    alt=(np.abs(r)*H[-2].std(0)).argmax(1)
    return np.stack([c,j[c],alt[c],np.sign(a[c])],1),j
def assay(W,n,seed):
    x=gm.gaussian(seed,n)
    ac=[];R=[];oracle=[]
    for i,ws in enumerate(W):
        states=[field.unpack(p.astype(float),16,10) for p in ws]
        data,j=score(states[-1],x)
        ac.append(data)
        R.append(np.stack([rules(w) for w in states]))
        u=[]
        for w in states:
            a,r,o=w
            h=impulse.pulse(w)[1]
            u.append((abs(r)*np.sqrt(np.mean(h*h,axis=0))).argmax(1)[data[:,0].astype(int)])
        oracle.append(np.stack(u))
    return np.stack(ac),np.stack(R),np.stack(oracle)
def display(t,ac,R,oracle):
    for k in range(3):
        print('target',k,'consistency',np.mean(ac[:,k:k+1,0]==ac[:,:,0],0),'positive',np.mean(ac[:,k,3]>0), 'SD',np.mean(ac[:,k,1]==ac[:,k,2]))
        a=ac[:,k,None,None,0]==R[:,:,:,0]
        b=ac[:,k,None,None,1]==R[:,:,:,1]
        print('age | receiver rule success unrestricted, positive, V,V+,a, diagonal, norm | sender with oracle | both | both+ | best sender rules with unrestricted receiver')
        for i,u in enumerate(t):
            if u not in (0,1024,2048,4096,8192,16384,32768,65536,131072,1048576):continue
            win=(a&b)[:,i]
            row=np.r_[a[:,i].mean(0),(oracle[:,i,k]==ac[:,k,1]).mean(),win[:,:2].mean(0),np.mean(R[:,i,0,1:]==ac[:,k:k+1,1],0)]
            print(u,row.round(3))
if __name__=='__main__':
    W,t=load(sys.argv[1]);n=int(sys.argv[2])
    print(len(W),n)
    ac,R,oracle=assay(W,n,882454)
    display(t,ac,R,oracle)
