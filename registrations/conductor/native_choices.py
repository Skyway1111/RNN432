from native_score import *
from experiments.reversal import advance
from experiments.tiny_sectors import measure
from scipy.special import logsumexp

@cache
def context(n):
    x=np.concatenate([np.random.default_rng(s+n).normal(size=(4096,n)) for s in (865800,865850)])
    return x,np.argsort(x,axis=1)[:,-2]
def values(state,size,check=False):
    d,n=size
    x,y=context(n)
    w=field.unpack(state,d,n)
    logits=np.concatenate([advance(w,np.zeros((4096,d)),xs)@w.Wo.T for xs in np.split(x,2)])
    rows=np.arange(len(x))
    win=logits.argmax(1)
    if check:
        net=initialize(0,size).double()
        torch.nn.utils.vector_to_parameters(torch.from_numpy(state),net.parameters())
        with torch.no_grad():
            truth=net[1](net[0](torch.from_numpy(x)[...,None])[1][0]).numpy()
        np.testing.assert_allclose(truth,logits,atol=1e-11)
        np.testing.assert_array_equal(truth.argmax(1),win)
    high=logits[rows,win]
    strict=(logits==high[:,None]).sum(1)==1
    lse=logsumexp(logits,axis=1)
    scores=[(win==y).mean(),np.mean(lse-logits[rows,y]),np.exp(high-lse).mean(),np.mean(strict&(win==y)),np.mean(~strict)]
    if n==2:
        mass,acc,mirror=measure(w)
        scores.extend([*mass,acc,mirror])
    return win,np.array(scores)
def candidates(g,b,obs):
    return {**{k:g[k] for k in ('N','Z','R','D','C','B','V','A','independent','full','distill','inertia','K','diag','cut','repeat_m','reset','reverse','low','ridge','fixed')},
            'Z+DC':g['Z']+b['D-C'],'Z+M':g['Z']+b['M'],'Z+V':g['Z']+g['V'],'base':obs*0}
def facts(p,ref,truth):
    same=p==truth
    changed=ref!=truth
    move=p!=ref
    hit=same&changed
    return np.array([v.mean(1) for v in (same,~same&~changed,move,hit,~same&changed&move,same&~changed)]).T
def assess(job):
    p,size=job
    labels,weights=p
    preds,metrics=zip(*(values(w,size) for w in weights))
    preds=np.stack(preds)
    assert np.isfinite(metrics).all()
    N=preds[labels.index('N')]
    data=np.column_stack([metrics,*[facts(preds,preds[labels.index(k)],N) for k in ('base','Z')]])
    return data
def pilot():
    rng=np.random.default_rng(32)
    for size in sizes:
        t=process_time()
        d,n=size
        p=flat(initialize(0,size))
        a=np.tile(rng.normal(size=(len(arms),len(p)))*.01,(3,1,1))
        f=np.tile(rng.normal(size=(len(keys),len(p)))*.01,(3,1,1))
        _,g,_,b,_=split(size,a,f,a[:,0])
        choices=candidates(g,b,a[:,0])
        labels=tuple(choices)
        mat=np.stack([v[0] for v in choices.values()])+p
        for w in mat[:2]:
            values(w,size,True)
        res=assess(((labels,mat),size))
        m=res[:,-12:-6]
        np.testing.assert_allclose(m[:,0],m[:,3]+m[:,5])
        np.testing.assert_allclose(m[:,2],m[:,3]+m[:,4]+m[:,1])
        print(size,res.shape,process_time()-t)
def run(size):
    tic=process_time()
    st,f,y,rep=read_group(size)
    with ThreadPoolExecutor(2) as pool:
        for j,age in enumerate(ages):
            for h,t in enumerate(horizons):
                if age!=4096 and t!=64:continue
                _,g,_,b,_=split(size,y[:,j,h],f[:,j,h],rep[:,j,h])
                choices=candidates(g,b,y[:,j,h,0])
                labels=tuple(choices)
                p=np.stack(list(choices.values()),axis=1)+st[:,j,0,None]
                values_=np.stack(list(pool.map(assess,[((labels,w),size) for w in p])))
                save(root/f'choices_{size[0]}_{age}_{t}.npz',scores=values_,labels=np.asarray(labels))
                print('choices',size,age,t,process_time()-tic,sha256(values_.tobytes()).hexdigest(),flush=True)
def report(size,age,t):
    tab=np.load(root/f'choices_{size[0]}_{age}_{t}.npz')
    scores,labels=tab['scores'],list(tab['labels'])
    n=len(scores)
    wt=boot(n)
    print(size,age,t,'accuracy loss confidence strict ties (n2 exact class0 tie class1 acc mirrored)')
    for k,name in enumerate(labels):
        print(name,*scores[:,k,:-12].mean(0).round(6))
    for ref,sl in [('from-start',slice(-12,-6)),('from-reset',slice(-6,None))]:
        print(ref,'agreement spurious moves exact other same-old recall precision F1')
        result={}
        for k,name in enumerate(labels):
            V=wt@scores[:,k,sl]
            moved=wt@scores[:,labels.index('N'),sl][:,2]
            with np.errstate(divide='ignore',invalid='ignore'):
                rec=V[:,3]/moved
                prec=V[:,3]/V[:,2]
                f=2*V[:,3]/(moved+V[:,2])
            result[name]=(rec,prec,f)
            print(name,*V[0].round(6),*map(band,(rec,prec,f)))
        for a,c in [('D','V'),('distill','K'),('Z+DC','Z+V'),('Z+M','Z+V'),('D','independent')]:
            print(a,c,'paired R,P,F1',*[band(u-v) for u,v in zip(result[a],result[c])])
    for a,c in [('N','Z'),('N','R'),('D','C'),('N','base'),('D','base'),('V','base'),('A','base'),('full','base'),('distill','base')]:
        z=wt@(scores[:,labels.index(a),:3]-scores[:,labels.index(c),:3])
        print('delta acc CE conf',a,c,*map(band,z.T))
    print('concise',size,age,t,'rate D/V/FD/full/repeat recall prec f1')
    for name in ('N','D','V','distill','full','independent','Z','A','Z+DC','Z+M','Z+V'):
        sl=slice(-12,-6) if name[:2]!='Z+' else slice(-6,None)
        val=scores[:,labels.index(name),sl].mean(0)
        truth=scores[:,labels.index('N'),sl].mean(0)
        print(name,*np.round([val[2],val[3]/truth[2],val[3]/val[2],2*val[3]/(val[2]+truth[2])],6))
if __name__=='__main__':
    if sys.argv[1]=='test':pilot()
    elif sys.argv[1]=='collect':
        for s in sizes[::-1]:run(s)
    elif sys.argv[1]=='report':
        for s in sizes:
            for age in ages:
                for t in horizons if age==4096 else (64,):report(s,age,t)
