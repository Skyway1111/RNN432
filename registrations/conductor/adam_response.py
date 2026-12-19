from adam_tangent import *
def spectrum(A,p):
    l,u=eigh(A*p*p[:,None])
    return l[::-1],u[:,::-1]
def transfer(l,eta=1):
    m=np.zeros_like(l);w=m.copy()
    z=[]
    for t in range(4096,4160):
        rate=eta*.01*(t/16384*.01**(2*t/2**20))
        m=.9*m+.1*(1-l*w)
        w=(1-.001*rate)*w+rate*m
        if t+1-4096 in times:z.append(w.copy())
    return np.stack(z)
def prepare(A,p):
    l,u=spectrum(A,p)
    return l,u,transfer(l)
def response(grad,p,u,t):
    a=(grad*p)@u
    return -((t[:,None]*a)@u.T)*p
def one(job):
    i,s,w,G=job
    H,K=np.load(dir0/f'gram{s}.npy')
    p=(np.sqrt(w[2]/(1-.999**4096))+1e-8)**-.5
    l,u,f=prepare(H,p)
    r=f[:,0]
    bare=transfer(np.zeros(1))
    n=G[:,1].mean(0,keepdims=True)
    d=disp(G)
    g=d.mean(0)
    src=g[1:2]
    z={}
    z['H']=response(g,p,u,f)
    z['fixed']=-(bare[:,:,None]*src*p**2)
    z['diag']=-transfer(np.diag(H)*p**2)[:,None,:]*src*p**2
    lk,uk,fk=prepare(K,p)
    z['K']=response(src,p,uk,fk)
    z['Ktr']=response(src,p,uk,transfer(lk*l.sum()/lk.sum()))
    z['capH']=response(src,p,u,transfer(l.clip(max=10000)))
    for k in [1,4,8,16,32,64,128]:
        z['h'+str(k)]=response(src,p,u,np.where(np.arange(len(l))<k,f,bare))
        z['stop'+str(k)]=response(src,p,u,np.where(np.arange(len(l))<k,0.,bare))
    sd=src.size
    for tag,q in [('raw',np.ones(sd)),('adam',p)]:
        for label,A in [('K',K),('H',H)]:
            if tag=='adam' and label=='K':eig,vec=lk,uk
            elif tag=='adam':eig,vec=l,u
            else:eig,vec=spectrum(A,q)
            proj=(d*q)@vec
            gcross=proj[0]*proj[1]
            term=gcross.cumsum(-1)
            # cumulative norm, cosine with true and residual after top k
            h=proj[:,1:2]
            prod=(proj*h[::-1]).mean(0)
            err=(proj-h)
            residual=err[0]*err[1]
            z[tag+label]=np.stack([term,prod.cumsum(-1),residual.cumsum(-1),np.tile(eig,(len(g),1))])
    z['Hforces']=np.stack([l,p,((src*p)@u)[0]])
    z['Hlead']=u[:,:16]
    return z
def predict():
    w,f,df,a=data()
    jobs=[(i,s,w[i],f[i,:,0]) for i,s in enumerate(seeds)]
    with ThreadPoolExecutor(2) as pool:rows=list(pool.map(one,jobs))
    np.savez(dir0/'response.npz',**{k:np.stack([z[k] for z in rows]) for k in rows[0]})
def summarize():
    w,f,df,a=data()
    v=dict(np.load(dir0/'response.npz'))
    vals=v['Hforces'][:,0]
    print('eta largest',np.quantile(vals[:,0]*.0025,[0,.1,.5,.9,.95,1]))
    knots=[1,2,4,8,16,32,64,128,256,432]
    for name in ['rawK','rawH','adamK','adamH']:
        total,cross,errors,eig=v[name].mean(0)
        print(name)
        print('k, trace share; energy share of switch and T, cosine of residual T to switch, residual T MSE/switch, P, Q, H5')
        for k in knots:
            x=k-1
            left=total[:,-1]-total[:,x]
            joint=cross[:,-1]-cross[:,x]
            with np.errstate(invalid='ignore',divide='ignore'):
                r=joint/np.sqrt(left*left[1])
                e=(errors[:,-1]-errors[:,x])/left[1]
                print(k,*np.round([eig[1,:k].sum()/eig[1].sum(),total[1,x]/total[1,-1],total[2,x]/total[2,-1],r[2],e[2],r[3],r[6],r[8]],4))
    actual=disp(a[:,0])
    for j,t in enumerate(times):
        print('time',t)
        target=actual[:,j,1]
        line('dynamic',stats(disp(df)[:,j,1],target))
        line('initial',stats(disp(f.mean(1))[:,j+1,1],target))
        for key,b in v.items():
            if key in ('Hlead','Hforces','rawH','rawK','adamH','adamK'):continue
            if key.startswith(('h','stop')) and t!=64:continue
            line(key,stats(b[:,j,int(key=='H')],target))
        if t in (16,64):
            print('H follows own actual')
            for q,k in enumerate(names[1:],1):
                line(k,stats(v['H'][:,j,q],actual[:,j,q]))
            print('reversals vs initial sign for R')
            R=slice(16,272)
            init=v['fixed'][:,j,0,R]
            for code,pred in [('H',v['H'][:,j,1,R]),('dyn',disp(df)[:,j,1,R]),('act',target[:,R]),('rep',disp(a[:,1])[:,j,1,R])]:
                mask=pred*init<0
                hit=pred*target[:,R]>0
                print(code,'reverses',mask.mean(),'hits',hit[mask].mean(),'else',hit[~mask].mean(),'true reversed energy share',np.sum(target[:,R][mask]**2)/np.sum(target[:,R]**2))
if __name__=='__main__':
    if 'collect' in sys.argv:predict()
    summarize()
