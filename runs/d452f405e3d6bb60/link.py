"""Supplementary test on spontaneous native first reversals. C is the recurrent edge k <- j."""
from native import *

FIRST=1828768
TREAT=['native','mask','flip','flipOnly','back','zero','away','self','input','early','late','cycleEarly','cycleLate']
DURATION=64
OFFSET=12


def qualifying(x,e):
    z=np.stack([canonical(s,j,p)[0] for s,j,p in zip(e['state'],x['j'],x['p'])])
    return (e['t']<=WARM-512)&(z[:,0]<0)&(z[:,1]<0)&(z[:,4]<0)&(z[:,5]>0)&(z[:,7]<0)


def select_events(x,e):
    i=qualifying(x,e)
    return tuple({k:v[i] for k,v in a.items()} for a in [x,e])


def flipped(item,e):
    j=int(item['j'])
    s=e['state'].copy()
    s[0,2+2*(1-j)+j]*=-1
    return dict(e,state=s)


def forecast_link(job):
    x,e,h,c=job
    modified=flipped(x,e)
    hold=np.array([0,DURATION,DURATION,0]+[DURATION]*5+[max(0,q+d) for q in [h,c] for d in [-OFFSET,OFFSET]])
    w=np.stack([polar(x,modified,hold[TREAT.index(key)])[-1] for key in ['flip','flipOnly','early','late']])
    return dict(seed=x['seed'],h=h,cycle=c,hold=hold,tau=forecast(x,modified),
                win=(w[:,0]<0)&(w[:,4]>0),w=physical(w,x['j'],x['p']))


def forecasts(x,e):
    jobs=[(row(x,i),row(e,i)) for i in range(len(x['seed']))]
    h=list(paired(lambda q:transition(q[0],flipped(*q)),jobs))
    return stack(list(paired(forecast_link,[(i,t,a,b) for (i,t),a,b in zip(jobs,h,np.roll(h,-1))])))


def trial(job):
    x,e,f,stage=job
    j,p=int(x['j']),int(x['p'])
    c,l=2+2*(1-j)+j,2+3*j
    t=int(e['t'])
    hold=f['hold']
    narm=len(TREAT)
    s=np.tile(e['state'],(narm,1,1))
    aux=np.tile(e['aux'],(narm,1))
    w=s[:,0]
    C=w[0,c]
    assert C<0 and len(hold)==narm
    for k in ['flip','flipOnly','early','late','cycleEarly','cycleLate']:w[TREAT.index(k),c]*=-1
    w[TREAT.index('zero'),c]=0.
    w[TREAT.index('away'),c]*=3
    w[TREAT.index('self'),l]-=2*C
    w[TREAT.index('input'),j]+=p*2*C
    initial=w.copy()
    cfg=np.array([arm(0,'a0',t+int(k)) for k in hold],np.int32)
    rg=rng(x['seed'],stage)
    if stage==1:rg.bit_generator.state=json.loads(str(e['rng']))
    buf=np.empty((BLOCK,narm,10))
    lib=build();stock=tiny._kernel()
    back=TREAT.index('back')
    turns=0
    for u in range(t,WARM,BLOCK):
        n=min(WARM-u,BLOCK)
        xy=rg.standard_normal((n,2,BATCH))
        if u!=t:
            stock(u,n,narm,xy,s,buf,np.zeros((narm,2),np.int32))
            continue
        assert n==BLOCK
        # With C<0 reflect only the retained gradient into A before m. The raw square stays unchanged.
        for b in range(DURATION):
            neg=w[back,c]<0
            old,m=w[back,j],s[back,1,j]
            lib(stock,t+b,1,narm,j,p,cfg,xy[b],s,aux,buf[b])
            if neg:
                lr=next_step(t+b)
                mm=1.8*m-s[back,1,j]
                s[back,1,j]=mm
                v=s[back,2,j]/(1-.999**(t+b+1))
                buf[b,back,j]=w[back,j]=(1-.001*lr)*old-lr*mm/(np.sqrt(v)+1e-8)
                turns+=1
        lib(stock,t+DURATION,n-DURATION,narm,j,p,cfg,xy[DURATION:],s,aux,buf[DURATION:])
        release=initial.copy()
        idx=np.flatnonzero(hold)
        release[idx]=buf[hold[idx]-1,idx]
        land=buf[np.array([1,16,32,64,128,256,512])-1].copy()
        tau=time_to(p*buf[:,:,j]<=-.01)
        recross=time_to(p*buf[:,:,j]>=0)
    return dict(seed=x['seed'],initial=initial,release=release,land=land,tau=tau,recross=recross,warm=w.copy(),turns=turns)


def run_trials(x,e,f,stage):
    build()
    return stack(list(paired(trial,[(row(x,i),row(e,i),row(f,i),stage) for i in range(len(x['seed']))])))


def development(limit):
    xx,ee=[],[]
    for label in ['ordinaryN','moreN']:
        x,_=cohort(label,HERE)
        e=load(HERE/f'{label}_stop.npz')
        xx.append(x);ee.append(e)
    x,e=select_events(*[{k:np.concatenate([z[k] for z in sets]) for k in sets[0]} for sets in [xx,ee]])
    x,e=[{k:v[:limit] for k,v in y.items()} for y in [x,e]]
    kernel_polar()
    f=forecasts(x,e)
    y=run_trials(x,e,f,1)
    for label in ['ordinaryN','moreN']:
        was=load(HERE/f'{label}_out.npz')
        common,a,b=np.intersect1d(y['seed'],was['seed'],return_indices=True)
        for name,old in [('native','f0'),('mask','f64')]:
            i,j=TREAT.index(name),KEYS.index(old)
            np.testing.assert_array_equal(y['warm'][a,i],was['warm'][b,j])
            np.testing.assert_array_equal(y['land'][a,-1,i],was['post'][b,j])
    print('native and unflipped control replays match')
    print(TREAT,'n',len(x['seed']))
    for tag,w in [('onset',y['initial']),('post512',y['land'][:,-1]),('warm',y['warm'])]:
        z=point(w)
        print(tag,'both',(z[:,:,0]==0).sum(0),'accuracy',z[:,:,2].mean(0))
    print('growth MAE',abs(y['tau'][:,2]-f['tau']).mean(),'h*',f['h'])


if __name__=='__main__' and sys.argv[1]=='development':development(int(sys.argv[2]))


def prepare_link(target=768):
    build();kernel_polar()
    start=time.process_time()
    xx,ee=[],[]
    for off in range(0,target,128):
        if target==768 and time.process_time()-start>99:break
        jobs=[(s,tiny.initial(s),0,0) for s in range(FIRST+off,FIRST+off+128)]
        x=stack(list(paired(prefix,jobs)))
        idx=np.flatnonzero(role(x['state'][:,0],x)[0]>0)
        e=stack(list(paired(lambda i:variant('ordinaryN',row(x,i)),idx)))
        xx.append(x);ee.append(e)
        print('ordinary prefixes',off+128,'CPU',time.process_time()-start,flush=True)
    x,e=[{k:np.concatenate([z[k] for z in sets]) for k in sets[0]} for sets in [xx,ee]]
    print('frozen selection n',len(x['seed']))
    store(TMP/'link_prefix.npz',x)
    store(TMP/'link_stop.npz',e)
    x={k:v[role(x['state'][:,0],x)[0]>0] for k,v in x.items()}
    np.testing.assert_array_equal(x['seed'],e['seed'])
    x,e=select_events(x,e)
    f=forecasts(x,e)
    store(TMP/'link_forecast.npz',f)


def sets_at(root):
    x,e,f=[load(root/f'link_{label}.npz') for label in ['prefix','stop','forecast']]
    n=len(x['seed'])
    np.testing.assert_array_equal(x['seed'],np.arange(FIRST,FIRST+n))
    mask=role(x['state'][:,0],x)[0]>0
    x={k:v[mask] for k,v in x.items()}
    np.testing.assert_array_equal(x['seed'],e['seed'])
    print('all,aligned,no reversal,late,eligible time,qualifying',n,len(e['t']),sum(e['t']>WARM),
          sum((e['t']<=WARM)&(e['t']>WARM-512)),sum(e['t']<=WARM-512),sum(qualifying(x,e)))
    x,e=select_events(x,e)
    np.testing.assert_array_equal(x['seed'],f['seed'])
    return x,e,f


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare':prepare_link(*map(int,sys.argv[2:]))
    if mode=='trial':
        x,e,f=sets_at(TMP)
        for stage in map(int,sys.argv[2:]):
            store(TMP/f'link_out{stage}.npz',run_trials(x,e,f,stage))
    if mode=='pack':
        for path in sorted(TMP.glob('link_*.npz')):store(HERE/path.name,load(path))
