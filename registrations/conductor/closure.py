from lag import *
from az.gauss import relu_moments,phi,ndtr

def propagate(w,mode='full',history=False):
    a,r,o=w
    m=np.zeros_like(a)
    S=np.zeros_like(r)
    gates=[]
    H=[]
    for j in range(len(o)):
        u=r@m
        v=r@S@r.T+np.outer(a,a)
        if mode=='full':
            m,S,p=relu_moments(u,v)
        else:
            if mode=='mean':v=np.outer(a,a)
            s=np.sqrt(np.maximum(np.diag(v),1e-90))
            p=ndtr(u/s)
            m=u*p+s*phi(u/s)
            diag=np.diag(v)*p+u*m-m*m
            S=np.diag(diag)
            if mode=='first':
                S=v*p*p[:,None]
                np.fill_diagonal(S,diag)
        gates.append(p)
        H.append((m,S,p))
    if history:return H
    return np.stack(gates)[:,None]
def coserr(v,t):
    return np.sum(v*t)/(np.linalg.norm(v)*np.linalg.norm(t)),np.linalg.norm(v-t)/np.linalg.norm(t)
def compare(w,x,return_values=False):
    mask,h=masks(w,x)
    t=impulses(w,mask,len(w.Wo))
    m=mask.mean(1,keepdims=True)
    g=[propagate(w,k) for k in ['full','diag','first','mean']]+[m,np.full_like(m,.5),np.broadcast_to(m.mean(0),m.shape)]
    a=[deterministic(w,v) for v in g]
    if return_values:return t,g,a
    taught=teacher(w,x,h)
    rate=field.terms(x.shape[1])[2]
    return np.array([[*coserr(oview(w,z),oview(w,t)),*coserr(invariant(w,z),invariant(w,t)),
                      *coserr(invariant(w,rate*center(z)),invariant(w,taught)),
                      np.abs(y-m).mean(),np.abs(y-m).max()] for z,y in zip(a,g)])
if __name__=='__main__':
    tic=process_time()
    x=panel(10,13,866401)
    print('rows full diag first mean empirical half pooled')
    for step in zoo.SEQS:
        v=[]
        for i in zoo.SEEDS:
            w=zoo.checkpoint(i,step)
            v.append(compare(w,x))
        q=np.stack(v)
        print(step//1024,'cos B',q[:,:,0].mean(0).round(3),'err',q[:,:,1].mean(0).round(3),'singles full',q[:,0,1].round(3),'err O-grad',q[:,:,5].mean(0).round(3),'gate MAE',q[:,:,6].mean(0).round(3))
    print('CPU',process_time()-tic)
