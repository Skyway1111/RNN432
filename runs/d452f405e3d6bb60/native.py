"""Transfer the post-crossing prediction to full native readout histories."""
from acquire import *
from choices import geometry,compare
from report import stat,group,role,quant,point,summary,pairs

LABELS=['ordinaryN','ordinaryNZ','selectedN']
KEYS=['f0','f32','f64','f96','f128','f192','f256','f512','d-12','d12','d-4','d4','early','late','atc0','atcL']
GRID_H=np.array([0,32,64,96,128,192,256,512])
T_COUNT=128


def cohort(label,root):
    if label.startswith('ordinary') or label=='moreN':
        x=load(root/('moreN_prefix.npz' if label=='moreN' else 'ordinary_prefix.npz'))
        idx=np.flatnonzero(role(x['state'][:,0],x)[0]>0)
    else:
        x=take(load(root/'screen.npz'),N)
        idx=np.arange(T_COUNT)
    return {k:y[idx] for k,y in x.items()},idx


def variant(label,item):
    # The shadow is now inert. Both readout columns retain all v terms.
    q=dict(item,tail=item['state'][2])
    return event(q,arm_name='a0' if label.endswith('NZ') else 'none')


def specs(t,h,c):
    arms=event_arms(t,h,c)
    arms['f512']=arm(0,'a0',t+512)
    return {k:arms[k] for k in KEYS}


def prediction(job):
    item,evt,h,c=job
    t=evt['t']
    arms=specs(t,h,c)
    holds=np.array([a[3]-t for a in arms.values()])
    w=np.stack([polar(item,evt,a[3]-t,a[7])[-1] for a in arms.values()])
    return dict(seed=item['seed'],h=h,cycle=c,hold=holds,win=(w[:,0]<0)&(w[:,4]>0),
                w=physical(w,item['j'],item['p']),tau=forecast(item,evt))


def prepare(label):
    panel,idx=cohort(label,TMP)
    e=stack(list(paired(lambda i:variant(label,row(panel,i)),range(len(idx)))))
    store(TMP/f'{label}_stop.npz',e)
    ids=np.flatnonzero(e['t']<=WARM-512)
    print(label,'cut count',len(idx),'complete events',len(ids))
    if not len(ids):return
    q=[(row(panel,i),row(e,i)) for i in ids]
    h=list(paired(lambda x:transition(*x),q))
    f=stack(list(paired(prediction,[(s,evt,h0,h1) for (s,evt),h0,h1 in zip(q,h,np.roll(h,-1))])))
    store(TMP/f'{label}_forecast.npz',f)


def suffix_native(item,evt,fc,stage=1):
    t=int(evt['t'])
    cfg=np.array(list(specs(t,fc['h'],fc['cycle']).values()),np.int32)
    narm=len(cfg)
    rg=rng(item['seed'],stage)
    if stage==1: rg.bit_generator.state=json.loads(str(evt['rng']))
    s=np.tile(evt['state'],(narm,1,1))
    aux=np.tile(evt['aux'],(narm,1))
    buf=np.empty((BLOCK,narm,10))
    lib=build()
    hold=cfg[:,3]-t
    release=s[:,0].copy()
    for u in range(t,WARM,BLOCK):
        n=min(WARM-u,BLOCK)
        xy=rg.standard_normal((n,2,BATCH))
        lib(tiny._kernel(),u,n,narm,int(item['j']),int(item['p']),cfg,xy,s,aux,buf)
        if u==t:
            assert n==BLOCK
            post=buf[-1].copy()
            a=buf[:,:,item['j']]*item['p']
            tau=time_to(a<=-.01)
            mask=np.flatnonzero(hold>0)
            release[mask]=buf[hold[mask]-1,mask]
    return dict(seed=item['seed'],release=release,post=post,warm=s[:,0],tau=tau)


def follow(label,stage=1):
    x,idx=cohort(label,TMP)
    e=load(TMP/f'{label}_stop.npz')
    ids=np.flatnonzero(e['t']<=WARM-512)
    if not len(ids):return
    f=load(TMP/f'{label}_forecast.npz')
    np.testing.assert_array_equal(e['seed'][ids],f['seed'])
    q=stack(list(paired(lambda j:suffix_native(row(x,ids[j]),row(e,ids[j]),row(f,j),stage),range(len(ids)))))
    name='out' if stage==1 else 'second'
    store(TMP/f'{label}_{name}.npz',q)


def evaluate(label):
    x,idx=cohort(label,HERE)
    e=load(HERE/f'{label}_stop.npz')
    original=label.startswith('ordinary')
    z=load(HERE/('ordinary.npz' if original else 'base.npz')) if label!='moreN' else None
    names=ORD if original else list(BASE)
    name='NZ' if label.endswith('NZ') else 'N'
    role_id=names.index(name)
    if z is not None:
        real=z['w'][idx,:,role_id]
        np.testing.assert_array_equal(np.minimum(z['first'][idx,0,role_id],WARM+1),e['t'])
    valid=e['t']<=WARM-512
    print('Transfer',label,'cut aligned',len(idx),'no event through warm',np.sum(e['t']>WARM),
          'late',np.sum((e['t']>WARM-512)&(e['t']<=WARM)),'complete',np.sum(valid))
    print('Digest',digest(*e.values()))
    ids=np.flatnonzero(valid)
    if not len(ids):return
    for t in ([13,-1] if z is not None else []):
        y=point(real[:,t])
        for flag in (True,False):
            if np.any(valid==flag):print(label,flag,GRID[t],np.sum(y[valid==flag,0]==0),np.sum(valid==flag),y[valid==flag,2].mean())
    x={k:v[ids] for k,v in x.items()}
    y=load(HERE/f'{label}_out.npz')
    f=load(HERE/f'{label}_forecast.npz')
    print('Digest forecast and raw',digest(*f.values()),digest(*y.values()))
    np.testing.assert_array_equal(y['seed'],x['seed'])
    if name=='N' and z is not None:
        np.testing.assert_array_equal(y['warm'][:,0],real[ids,13])
        print('all immediate restores match native through 16384')
    origin=e['state'][ids,0]
    a,d,b,ee=role(origin,x)
    print('A<0,D>0/same B,E/sole in event',np.sum((a<0)&(d>0)),np.sum((b>0)&(ee<0)),np.sum(point(origin)[:,0]!=0))
    quant('event D',d)
    quant('event time',e['t'][ids]);quant('h*',f['h'])
    print('edge h* 1/384',np.sum(f['h']==1),np.sum(f['h']==384))
    for part in ['release','post','warm']:
        w=y[part];s=point(w);out=(s[:,:,0]==0).astype(float)
        summary(label+' '+part,KEYS,s,x)
        pairs(label+' '+part,w,KEYS,[('d12','f0'),('d12','d-12'),('atcL','atc0')])
        Y=lambda key:out[:,KEYS.index(key)]
        group(label+' '+part+' Y',{'d12−f0':Y('d12')-Y('f0'),'d12−d-12':Y('d12')-Y('d-12'),
               'd4−d-4':Y('d4')-Y('d-4'),'cycled':Y('late')-Y('early'),'L sham−zero':Y('atcL')-Y('atc0')})
        if part=='release': release=out
        if part!='warm': continue
        fixed=out[:,:8]
        hits=(fixed==f['win'][:,:8]).mean(1)
        if name=='NZ':
            stat('P6 '+label+' Y d12−d-12',Y('d12')-Y('d-12'),.35)
            stat('P6 '+label+' fixed hits',hits,.75)
        else:stat('P6 '+label+' Y d12−f0',Y('d12')-Y('f0'),.20)
        group(label+' hits',{'fixed':hits,'copy release':(release[:,:8]==fixed).mean(1),
           'threshold96':(fixed==(GRID_H>=96)).mean(1),'adaptive':(out[:,8:]==f['win'][:,8:]).mean(1),
           'always both':fixed.mean(1),'natural forecast':(out[:,0]==f['win'][:,0]).astype(float)})
        print('release misses d12 vs d−12',x['seed'][Y('d12')-Y('d-12')!=1])
        print('first d12 flip from losing actual N',x['seed'][(Y('d12')==1)&(Y('f0')==0)])
        print('f512 MAE',abs(f['tau']-y['tau'][:,7]).mean())
        print('mean behavioral forecast error vs actual +512, at warm, ideal solver at warm')
        errs=[(compare(geometry(u)[0],geometry(v)[0])[0],compare(geometry(u)[0],geometry(w)[0])[0],1-r[2])
            for u,v,w,r in zip(f['w'].reshape(-1,10),y['post'].reshape(-1,10),y['warm'].reshape(-1,10),s.reshape(-1,12))]
        print(np.mean(errs,0))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode!='evaluate':build();kernel_polar()
    if mode=='more':
        n=int(sys.argv[2])
        assert 0<n<=512 and n%128==0
        # Independent unselected starts, no horizon or response filtering before the A>0 screen.
        jobs=[(s,tiny.initial(s),0,0) for s in range(1828256,1828256+n)]
        store(TMP/'moreN_prefix.npz',stack(list(paired(prefix,jobs))))
        prepare('moreN')
        sys.exit()
    for label in sys.argv[2:] or LABELS:
        start=time.process_time()
        if mode=='prepare': prepare(label)
        elif mode=='follow': follow(label)
        elif mode=='repeat': follow(label,7)
        elif mode=='pack':
            for path in sorted(TMP.glob(label+'_*.npz')):store(HERE/path.name,load(path))
        elif mode=='evaluate': evaluate(label)
        else:raise ValueError(mode)
        if mode!='evaluate':print(label,'CPU',time.process_time()-start,flush=True)
    if mode=='evaluate' and (HERE/'moreN_out.npz').exists() and len(sys.argv)==2:
        evaluate('moreN')
        reports=[load(HERE/f'{lab}_out.npz') for lab in ['ordinaryN','moreN']]
        paths=np.concatenate([q['warm'] for q in reports])
        m=point(paths)
        gap=(m[:,KEYS.index('d12'),0]==0)*1.-(m[:,0,0]==0)
        stat('Pooled ordinaryN Y d12−f0',gap,.20)
        stat('Pooled ordinaryN accuracy d12−f0',m[:,KEYS.index('d12'),2]-m[:,0,2])
        if (HERE/'moreN_second.npz').exists():
            second=[load(HERE/f'{lab}_second.npz') for lab in ['ordinaryN','moreN']]
            fo=[load(HERE/f'{lab}_forecast.npz') for lab in ['ordinaryN','moreN']]
            pred=np.concatenate([g['win'] for g in fo])
            for x,y in zip(reports,second): np.testing.assert_array_equal(x['seed'],y['seed'])
            for col in ('post','warm'):
                repeat=point(np.concatenate([g[col] for g in second]))
                shown=point(np.concatenate([g[col] for g in reports]))
                orig=shown[:,:,0]==0
                win=repeat[:,:,0]==0
                print('Independent spontaneous-event streams',col,'N',len(win),'arms',KEYS)
                print('first,repeat wins,disagree,forecast misses',orig.sum(0),win.sum(0),(win!=orig).sum(0),(win!=pred).sum(0))
                a,b,c=KEYS.index('d12'),KEYS.index('d-12'),0
                group('second stream '+col,{'d12−f0':win[:,a]*1.-win[:,c],'d12−d-12':win[:,a]*1.-win[:,b],
                      'd12−f0 accuracy':repeat[:,a,2]-repeat[:,c,2],
                      'fixed hits':(win[:,:8]==pred[:,:8]).mean(1),'adaptive hits':(win[:,8:]==pred[:,8:]).mean(1)})
