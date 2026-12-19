"""Prespecified acquisition. An event is collected and forecast before continuing from its state."""
from window import *
from choices import support

BASE={
  'N':arm(0),'F':arm(),'NQ4':arm(0,'Q',5632),
  'FQ4':arm(1,'Q',5632),'FQ8':arm(1,'Q',8192),'FQ12':arm(1,'Q',12288),
  'FQ':arm(1,'Q'),'FQlate':arm(1,'Q',lo=12288),'FX':arm(1,'X'),'FA':arm(1,'A'),
  'FAlog':arm(1,'alog'),'Flog':arm(1,'log'),'FQlog':arm(1,'qlog'),
  'FQv':arm(1,'Q',control='v'),'FQother':arm(1,'Q',control='other'),
  **{'FQ4'+x:arm(1,'Q',5632,swap=x,when=5632) for x in ('d','v','dv','sham')},
  'FQhit':arm(1,'Q',swap='d',when=-1537),
  'Z':arm(1,'a0'),'Q0':arm(1,'q0'),'X0':arm(1,'x0'),'Fix':arm(1,'afix'),
  **{'Z'+c:arm(1,'a0',control=c) for c in ('m','v','other','len')},
  'NZ':arm(0,'a0'),'NQ0':arm(0,'q0'),'Lit':arm(1,'lit')}
ORD='N F NQ4 FQ FA Z Q0 X0 Zv NZ'.split()
ALT='N F NQ4 FQ4 FQ FX FA Z Q0 X0 NZ'.split()
LAND=np.array([1,16,32,64,96,128,160,192,256,384,512])
POST=np.array([64,96,128,160,192,256,384,512])
MODELS=(5,4,3,8)
GAINS=['Z','c0','cL','c4','c25']


def event_arms(t,h,cyclic):
    def spec(hold,site=0):
        return arm(1,'a0',min(WARM,t+max(0,hold)),site=site,on=t,off=min(t+256,WARM))
    return {**{name:spec(WARM,i) for i,name in enumerate(GAINS)},
            **{f'f{d}':spec(d) for d in FIXED},
            **{f'd{b}':spec(h+b) for b in SHIFTS},
            'early':spec(cyclic-12),'late':spec(cyclic+12),
            **{'at'+name:spec(h+12,i) for i,name in enumerate(GAINS) if i},
            'fastEarly':spec(h-12,3)}


NAMES=list(event_arms(0,0,0))
CYCLIC=['early','late']
CROSS=['d-12','d12','d-36','d36','atc0','atcL','atc4','atc25','fastEarly']
ALT_EV=GAINS+CROSS+['d-4','d4','f0','f96','f192']


def time_to(q):
    return np.where(q.any(axis=0),q.argmax(axis=0)+1,SENTINEL)


def predictions(job):
    item,evt,h,cyclic=job
    t=int(evt['t'])
    arms=event_arms(t,h,cyclic)
    j,p=int(item['j']),int(item['p'])
    times=[forecast(item,evt,site=i) for i in range(5)]
    times.extend(forecast(item,evt,m) for m in ('rest','frozen','drift'))
    paths=[]
    for m in MODELS:
        # Up to 512 post-event steps. For a late event mask and site edits stop no later than warmup.
        z=np.stack([polar(item,evt,max(0,stop-t),site,m) for _,_,_,stop,_,_,_,site,_,_ in arms.values()],axis=1)
        paths.append(z)
    z=np.stack(paths,axis=1)
    w=physical(z[POST-1,0],j,p)
    return dict(seed=item['seed'],h=h,cyclic=cyclic,tau=np.array(times),w=w,
                hold=np.array([a[3]-t for a in arms.values()]),a=time_to(z[:,:,:,0]<=-.01),
                d=time_to(z[:,:,:,4]>0),win=(z[-1,:,:,0]<0)&(z[-1,:,:,4]>0),
                last=physical(z[-1],j,p))


def make_predictions(panel,events):
    kernel_polar()
    items=list(zip(map(lambda i:row(panel,i),range(len(panel['seed']))),
                   map(lambda i:row(events,i),range(len(events['seed'])))))
    hs=np.array(list(paired(lambda job:transition(*job),items)))
    cycled=hs.copy()
    for mask in [events['t']<=WARM-SENTINEL,events['t']>WARM-SENTINEL]:
        cycled[mask]=np.roll(hs[mask],-1)
    return stack(list(paired(predictions,[(x,e,h,c) for (x,e),h,c in zip(items,hs,cycled)])))


def base_path(item,arms=BASE,stage=1,end=LATE):
    j,p=int(item['j']),int(item['p'])
    configs,state,logs=setup(item,arms)
    rg=suffix(item,stage)
    out=np.empty((BLOCK,len(arms),10))
    release=np.zeros((len(arms),2),np.int32)
    records=[state[:,0].copy()]
    stats=[]
    train,edit=tiny._kernel(),build()
    first=np.full((2,len(arms)),end+1,np.int32)
    for t in range(CUT,end,BLOCK):
        n=min(BLOCK,end-t)
        xy=rg.standard_normal((n,2,BATCH))
        if t<WARM:
            edit(train,t,n,len(arms),j,p,configs,xy,state,logs,out)
        else:
            train(t,n,len(arms),xy,state,out,release)
        if not np.isfinite(out[:n]).all(): raise ValueError((item['seed'],t))
        for i,test in enumerate([p*out[:n,:,j]<0,p*(out[:n,:,8+j]-out[:n,:,6+j])>0]):
            first[i]=np.minimum(first[i],np.where(test.any(0),t+1+test.argmax(0),end+1))
        for u in GRID[(GRID>t)&(GRID<=t+n)]:
            records.append(out[u-t-1].copy())
        if t+n in (5632,WARM): stats.append(logs.copy())
        if t+n==WARM: warm=state.copy()
    assert np.isfinite(logs).all() and logs[:,6].max()<1e-10
    return dict(seed=item['seed'],w=np.stack(records),mom=warm[:,1:],first=first,stats=np.stack(stats))


def event_path(item,evt,fc,stage=1,names=NAMES,end=LATE):
    """Event-free rows retain a censored t and use the archived Z warm state on every branch."""
    t=int(evt['t'])
    start=min(t,WARM)
    j,p=int(item['j']),int(item['p'])
    arms=event_arms(t,fc['h'],fc['cyclic'])
    cfg=np.array([arms[name] for name in names],np.int32)
    narm=len(names)
    s=np.tile(evt['state'],(narm,1,1))
    logs=np.tile(evt['aux'],(narm,1))
    rg=rng(item['seed'],stage)
    if stage==1: rg.bit_generator.state=json.loads(str(evt['rng']))
    train,edit=tiny._kernel(),build()
    empty=np.zeros((narm,2),np.int32)
    buf=np.empty((BLOCK,narm,10))
    records=[]
    scores=[]
    t=start
    warm=s[:,0].copy()
    release=warm.copy()
    holds=cfg[:,3]-start
    while t<end:
        n=min(BLOCK,(WARM if t<WARM else end)-t)
        xy=rg.standard_normal((n,2,BATCH))
        if t<WARM:
            edit(train,t,n,narm,j,p,cfg,xy,s,logs,buf)
        else:
            train(t,n,narm,xy,s,buf,empty)
        if not np.isfinite(buf[:n]).all(): raise ValueError((item['seed'],t))
        if t-start<SENTINEL: scores.append(buf[:min(n,SENTINEL-t+start)].copy())
        if t+n==WARM: warm=s[:,0].copy()
        if t+n>WARM:
            for m in GRID[(GRID>t)&(GRID<=t+n)]:
                records.append(buf[m-t-1].copy())
        t+=n
    trace=np.concatenate(scores)
    assert len(trace)==SENTINEL
    rows=np.flatnonzero((holds>0)&(holds<SENTINEL))
    release[rows]=trace[holds[rows]-1,rows]
    release[holds>=SENTINEL]=warm[holds>=SENTINEL]
    a=p*trace[:,:,j]
    d=p*(trace[:,:,8+j]-trace[:,:,6+j])
    return dict(seed=item['seed'],land=trace[LAND-1],tau=time_to(a<=-.01),d=time_to(d>0),
                hold=holds,release=release,warm=warm,later=np.stack(records),end=s[:,0])


def special(kind,item,ev=None,fc=None):
    if kind in ('base','ordinary','altbase'):
        arms=BASE if kind=='base' else {x:BASE[x] for x in (ORD if kind=='ordinary' else ALT)}
        return base_path(item,arms,3 if kind=='altbase' else 1)
    return event_path(item,ev,fc,2 if kind=='alternate' else 1,ALT_EV if kind=='alternate' else NAMES)


def pilot(n):
    subset=list(seeds_dev(n))
    build();kernel_polar()
    def clock(name,fn,jobs):
        t=time.process_time()
        z=stack(list(paired(fn,jobs)))
        print(name,len(z['seed']),digest(*z.values()),'CPU',time.process_time()-t,flush=True)
        return z
    panel=stack(subset)
    events=clock('event',event,subset)
    f=make_predictions(panel,events)
    for kind in ['base','event','ordinary','altbase','alternate']:
        z=clock(kind,lambda i:special(kind,subset[i],row(events,i),row(f,i)),range(n))
        if kind=='base':
            ref=z['w'][:,13:,list(BASE).index('Z')]
            old=load(TMP/'old_route.npz')
            np.testing.assert_array_equal(z['w'][:,13,:2],old['w'][:n,[0,7]])
        if kind=='event':
            np.testing.assert_array_equal(z['warm'][:,0],ref[:,0])
            np.testing.assert_array_equal(z['later'][:,:,0],ref[:,1:])
            np.testing.assert_array_equal(z['hold'],np.minimum(f['hold'],WARM-events['t'][:,None]))
    print('archived N,F warm and full Z 16384..32768 via independent entry points exactly equal')


if __name__=='__main__':
    pilot(int(sys.argv[1]))
