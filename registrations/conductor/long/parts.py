from score import *
def mix(N,R,select):
    x=N.copy()
    A,B,l,q=c.coord(N)
    U,V,m,p=c.coord(R)
    if 'a' in select:x[:,:2]=R[:,:2]
    if 'c' in select:q=p
    if 'l' in select:l=m
    S=A+B;T=U+V
    a=(U/T if 'f' in select else A/S)
    s=T if 'S' in select else S
    if 'w' in select:l=c.width(R)*(s*a*(1-a))[:,None]
    return c.rebuild(x,a*s,(1-a)*s,l,q)
def weights(base,target,tag):
    n=geo(base)['theta'];r=geo(target)['theta']
    return c.expand(base,mix(n,r,tag))
def explore():
    a,b=load(OUT)
    x=b['state'][:,:,:2,0]
    h=geo(x)
    print('time, rms delta S f λ w cut a loga logp, N RMSE, fraction squared remaining after (a f S af fS fSl fSlc afSlc)')
    for j,t in enumerate(TAPS[4:],4):
        B,R=x[:,j].transpose(1,0,2)
        diff=lambda y:y[:,j,1]-y[:,j,0]
        rms=lambda x:np.sqrt(np.mean(x*x))
        total=rms(R-B)
        resid=lambda w:(rms(w-R)/total)**2
        print(t,np.round([rms(diff(u)) for u in (*(h[k] for k in ('S','f','l','width','cut')),h['theta'][...,:2],np.log(h['theta'][...,:2]),np.log(h['theta'][...,2:4]))],6),round(total,4),np.round([resid(weights(B,R,tag)) for tag in ('a','f','S','af','fS','fSl','fSlc','afSlc')],6))
    print('How good if differences at fork retained?')
    N,R=x[:,-1].transpose(1,0,2)
    for t in range(4,9):
        n,r=x[:,t].transpose(1,0,2)
        f=geo(n)['f'];g=geo(r)['f'];fn=geo(N)['f'];gn=geo(R)['f']
        logit=lambda x:np.log(x/(1-x))
        print(TAPS[t],*[np.round([comp(u,v),np.sum(u*v)/np.sum(u*u),np.mean((u-v)**2)/np.mean(v**2)],6) for u,v in [(r-n,R-N),(g-f,gn-fn),(logit(g)-logit(f),logit(gn)-logit(fn)),(r[:,6:]-n[:,6:],R[:,6:]-N[:,6:])]])
    a=geo(N)['f'];d=geo(R)['f']-a
    print('f quantiles',np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
    print('R−N',np.quantile(d,[0,.1,.25,.5,.75,.9,1]),'toward interior',(d*(a-.5)<0).mean())
    for tag in ('a','f','fS','fSw','af','afS','afSl'):
        guess=weights(N,R,tag)
        mse=np.mean((R-guess)**2,1);baseline=np.mean((R-N)**2,1)
        print(tag,'fraction',1-mse.mean()/baseline.mean(),'median',np.median(1-mse/baseline),'better',sum(mse<baseline))
    print('f,d,||Δw||²,||Δp||²,||Δa||² max')
    info=np.c_[a,d,((R-N)**2).sum(1),((R-N)[:,6:]**2).sum(1),((R-N)[:,:2]**2).sum(1)]
    print(info[np.argsort(-info[:,2])[:8]])
if __name__=='__main__':explore()
