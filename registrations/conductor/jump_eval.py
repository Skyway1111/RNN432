from jump_plan import *
@cache
def tests(n):
    u=np.concatenate([np.random.default_rng(i+n).standard_normal((8192,n)) for i in (871600,871700)])
    return u,u.argsort(1)[:,-2]
def decisions(x,y,w,z):
    a,r,o=field.unpack(w,*z);h=np.zeros((len(x),len(a)))
    for t in x.T:
        h=np.maximum(h@r.T+t[:,None]*a,0)
    return (h@o.T).argmax(1)
def grades(c,b,g,y):
    # fraction changed, predicted, hit, hit on target errors, all exact, actual wrong,
    # changed to wrong, corrected, spoiled, changed between distinct wrong answers
    hit=(c==g)&(c!=b)
    return np.asarray([(c!=b),(g!=b),hit,hit&(c!=y),c==g,c!=y,(c!=b)&(c!=y),
                        (c==y)&(b!=y),(c!=y)&(b==y),(c!=y)&(b!=y)&(c!=b)]).reshape(10,2,-1).mean(2)
def assess(job):
    s,z,_=job
    path=target(s,z,'scores')
    if path.exists():return s,z
    q=cut(s,z);v=dict(np.load(target(s,z,'prior')))
    x,y=tests(z[1]);a=np.load(target(s,z,'suffix'))['a']
    base=[decisions(x,y,p,z) for p in a[0,[15,63],0]]
    masks0=masks(v['v'],s)
    overlap={k:(masks0['T']&b).sum() for k,b in masks0.items()}
    rows={}
    for key,trajectories,scales in [('main',a,doses),('alt',np.load(target(s,z,'replica'))['a'],doses[::2])]:
        power=[];sign=[]
        for aa,u in zip(trajectories,scales):
            p=v['pred']*u
            power.append(summarize(aa,{**v,'pred':p},z))
            dx=aa[:,1:]-aa[:,0,None];sl=slice(z[0],z[0]*(z[0]+1))
            sign.append(.5+.5*(np.sign(dx[:,:,sl])*np.sign(p[:,None,sl])).mean(-1))
        rows[key+'_met']=np.stack(power)
        rows[key+'_sign']=np.stack(sign)
    choice=[]
    for aa,u in zip(a,doses):
        kp=[]
        for i,t in enumerate((15,63)):
            g=decisions(x,y,aa[t,0]+v['pred'][t]*u,z)
            kp.append(np.stack([grades(decisions(x,y,w,z),base[i],g,y) for w in aa[t,1:]]))
        choice.append(np.stack(kp))
    save(path,choice=np.stack(choice),overlap=np.array([overlap[k] for k in ('L','T','U','K','S','R')]),**rows)
    return s,z
if __name__=='__main__':
    g=starts if 'all' in sys.argv else range(865010,865011)
    launch(g,assess,'scores')
