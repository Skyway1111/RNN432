"""Score all naturally qualified interventions, including no-switch and tied outcomes."""
from forks import *
from metrics import *

def indices(z,v,key):
    table={(n,j,h):i for i,(n,j,k,h,_,_) in enumerate(v['i'])}
    ii,jj=np.where(z['land'][:,:,key]<=H)
    return np.array([table[(n,j,z['land'][n,j,key])] for n,j in zip(ii,jj)],dtype=int)

def signals(base,v,rows):
    s=v['i'][rows]
    groups=np.repeat(s[:,4],2)
    poles=base['p'][np.searchsorted(base['seed'],groups)]
    x=v['w'][rows].reshape(-1,v['w'].shape[2],5,8)
    obs=v['c'][rows].reshape(-1,v['c'].shape[2],11)
    return Panel(groups),poles,x,obs

def differences(label,panel,w,p,a,b,extra=False):
    return edits_table(label,panel,w[:,b],w[:,a],p,extra)

def direction(z,panel,p,w,c,pr,idx,which):
    name=LAND[which]
    event=which+1
    print('\nNear',name,'@+64, +512. n matched cuts',len(idx))
    quantiles('steps waited since first negative',pr['i'][idx,3])
    print('arm, route at +64 and +512, sustained now, Y at +64 and +512, next A negative')
    hit=c[:,:,0]==event
    late=c[:,:,10]==event
    sustain=c[:,:,3]>0
    y=support(w[:,:,4])
    for k,arm in enumerate(ALL):
        print(arm,np.round([hit[:,k].mean(),late[:,k].mean(),sustain[:,k].mean(),c[:,k,4].mean(),
                            y[:,k].mean(),c[:,k,5].mean()],6))
    contrast={}
    for site in ('L','C','K','D','mL','mC','mK','mD'):
        lo=ALL.index(site+'-');hi=ALL.index(site+'+')
        effect=hit[:,hi].astype(float)-hit[:,lo]
        effect2=late[:,hi].astype(float)-late[:,lo]
        contrast[site]=effect
        est=panel.value(site+' plus-minus route@64',effect)
        if (which,site) in [(0,'L'),(0,'mL'),(1,'mD'),(1,'D')]:
            bound('P3 '+name+' focus '+site+'@64',est,'>',.15 if site=='mL' else .40)
        if (which,site) in [(0,'L'),(1,'mD')]:
            bound('P3 initial '+site+' contrast',est,'>',.10)
            est2=panel.value(site+' route@512',effect2)
            bound('P3 '+site+' late contrast',est2,'>',0)
            panel.value('wrong-direction switch '+site,effect<0)
            panel.value('right-direction switch '+site,effect>0)
        delta=w[:,hi]-w[:,lo]
        delta[:,:,D:]/=SQ2
        print(' median norm ± difference at 0,1,8,64,512',np.median(np.linalg.norm(delta,axis=-1),axis=0))
    site,rival=('L','C') if not which else ('mD','mL')
    val=panel.value(site+' contrast minus '+rival,contrast[site]-contrast[rival])
    bound('P3 '+site+' advantage',val,'>',.25)
    if not which:
        bound('P3 initial L vs C',val,'>',.06)
    plus,minus=ALL.index(site+'+'),ALL.index(site+'-')
    for h in (3,4):
        differences('focal '+site+' +/- '+str((64,512)[h-3]),panel,w[:,:,h],p,plus,minus,True)
    first=pr['q'][idx]
    pref=first[:,:,:,0]==event
    full=(c[:,:,0]==event).reshape(len(idx),2,-1)
    take=[ALL.index(s) for s in ('N','own8','late8','cross8')+NAMES[1:]]
    y=full[:,:,take]
    guess=pref.mean(1)
    shock=pr['future'][idx]
    imp=(shock[:,:,L]>1) if not which else (shock[:,:,D]>0)
    now=(pr['one'][idx,:,L]>1) if not which else (pr['one'][idx,:,D]>0)
    # Keep N and eight pairs of signed moves for comparing projection and simulation.
    y=np.concatenate([y[:,:,:1],y[:,:,4:]],axis=2).astype(float)
    guess=np.column_stack([guess[:,0],guess[:,4:]])
    pred0=np.broadcast_to(y.mean((0,1)),y.shape)
    print('mean route scores by arm: Q, one impulse, observed',NAMES)
    print(np.round(np.stack([guess.mean(0),imp.mean(0),y.mean((0,1))]),5))
    for label,pred in [('Q',guess[:,None]),('projected',imp[:,None]),('immediate',now[:,None]),
                      ('pooled arm',pred0)]:
        panel.value('Brier@64 '+label,((pred-y)**2).mean(2))
    hi=NAMES.index(site+'+');lo=NAMES.index(site+'-')
    forecast=guess[:,hi]-guess[:,lo]
    actual=contrast[site].reshape(-1,2)
    panel.value('predicted signed focal change',np.repeat(forecast,2))
    panel.value('mean observation minus predicted focal change',actual-forecast[:,None])
    panel.value('focal absolute error on realized change',abs(actual-forecast[:,None]))
    chosen=np.repeat(abs(forecast)>=.5,2)
    if chosen.any():
        panel.value('right-direction switch when forecast gap >=.5',
                    (np.sign(forecast[:,None])==actual),chosen)
    so=pr['i'][idx]
    print('no-op yield if only qualifying S suffixes edited',contrast[site].sum()/(4*len(z['seed'])))
    print('count unique starts',len(np.unique(so[:,4])),'source futures',len(so))

def alternative(z,v,key,jx):
    q=indices(z,v,key+3)
    print('Simple proximity comparison paired where both variants reach',len(q))
    name=LAND[key];site='L' if key==0 else 'mD'
    imin,imax=ALL.index(site+'-'),ALL.index(site+'+')
    hit=(v['c'][:,:,:,0]==key+1).astype(float)
    gain=hit[:,:,imax]-hit[:,:,imin]
    table={(v['i'][i,0],v['i'][i,1]):i for i in q}
    pair=np.array([(i,table[(n,j)]) for i in jx for n,j in [tuple(v['i'][i,:2])] if (n,j) in table])
    if len(q):
        Panel(v['i'][q,4]).value('simple '+name+' effect',gain[q].mean(1))
    if len(pair):
        c,d=pair.T
        print('equal clock',len(pair),(c==d).sum())
        panel=Panel(v['i'][c,4])
        panel.value('projected−simple focal effect',np.mean(gain[c]-gain[d],1))
        panel.value('projected−simple wait',v['i'][c,3]-v['i'][d,3])
    print('simple vs projected no-op yields',gain[q].sum()/(4*len(z['seed'])),gain[jx].sum()/(4*len(z['seed'])))

def effects(base,z,v,pr,tm):
    print('\nP3 paired interventions. Times 0,1,8,64,512; stochastic predictions 20; two fresh futures per source landmark')
    np.testing.assert_array_equal(v['i'],pr['i'])
    print('number of draws',len(v['i']),'landmark counts by source',LAND,(z['land']<=H).sum((0,1)))
    print('duplicate rules at same clock evaluated once')
    selections=[indices(z,v,k) for k in range(5)]
    for k in (0,1):
        idx=selections[k]
        if len(idx):
            direction(z,*signals(base,v,idx),pr,idx,k)
            alternative(z,v,k,idx)
    idx=selections[2]
    if len(idx):
        p,pol,w,c=signals(base,v,idx)
        print('\nNear L* actual paired pre-update test',len(idx))
        g=v['g1'][idx].reshape(-1,len(ALL),8)
        hi=ALL.index('L+');lo=ALL.index('L-')
        for site in ('L+','L-','N','C+','C-','mL+','mL-'):
            j=ALL.index(site)
            print(site,'L gradient, expected positive self motion, actual positive, Y at 512',
                  g[:,j,L].mean(),np.mean(g[:,j,L]<0),np.mean(w[:,j,1,L]>w[:,j,0,L]),
                  np.mean(support(w[:,j,-1])))
        bound('P3 near root mean L+ gradient',p.value('L+ gL',g[:,hi,L]),'<',0.)
        bound('P3 near root mean L− gradient',p.value('L− gL',g[:,lo,L]),'>',0.)
        p.value('paired changed raw sign',g[:,hi,L]*g[:,lo,L]<0)
        p.value('paired changed Adam sign',(w[:,hi,1,L]-w[:,hi,0,L])*(w[:,lo,1,L]-w[:,lo,0,L])<0)
        differences('L± near root endpoint',p,w[:,:,-1],pol,hi,lo)
    print('\nFirst negative onset, unconditional S. Timings',TIMING)
    p,pol,w,c=signals(base,tm,np.arange(len(tm['i'])))
    print('immediate − delayed own at first')
    p.value('first survival contrast',c[:,1,3]-c[:,2,3])
    p.value('first Y gain +512',support(w[:,1,-1]).astype(float)-support(w[:,2,-1]))
    print('survival@64, Y@512 by arm',c[:,:,3].mean(0),support(w[:,:,-1]).mean(0))
    for origin in ('all','U'):
        mask=np.ones(p.size,bool) if origin=='all' else np.repeat(np.isin(tm['i'][:,4],base['seed'][base['u']]),2)
        print(origin,'first target signed 512 both gain with no-op outside S',
              (support(w[:,1,-1]).astype(float)-support(w[:,2,-1]))[mask].sum()/(4*(len(z['seed']) if origin=='all' else base['u'].sum())))
    print('\nHorizon +512 from each matched landmark, step masks have identical count, doses reported')
    idx=np.r_[selections[0],selections[1]]
    panel,pol,w,c=signals(base,v,idx)
    pairs={(n,r):i for i,(n,r,*_) in enumerate(tm['i'])}
    ini=np.array([pairs[(n,r)] for n,r,*_ in v['i'][idx]])
    base_t=tm['c'][ini].reshape(-1,len(TIMING),11)
    dose=v['dose'][idx].reshape(-1,len(ALL),9)
    y=support(w[:,:,-1]).astype(float)
    print('pooled matched first/decisive survival',base_t[:,:,3].mean(0),c[:,:len(TIMING),3].mean(0))
    print('pooled timing arms Y at 512',y[:,:len(TIMING)].mean(0))
    print('mean raw signed dose and mean L2 over time',dose.sum(2).mean(0)[:9],np.linalg.norm(dose,axis=2).mean(0)[:9])
    np.testing.assert_array_equal(dose[:,1,:8],dose[:,4,1:])
    for i in [5,6,7,8]:
        np.testing.assert_array_equal(abs(dose[:,1]),abs(dose[:,i]))
    on=c[:,1,3]-c[:,2,3]
    init=base_t[:,1,3]-base_t[:,2,3]
    bound('P3 survival own8 vs delayed',panel.value('persistence timing',on),'>',.2)
    bound('P3 persistence interaction',panel.value('persistence timing minus first',on-init),'>',.15)
    bound('P3 timing Y',panel.value('Y timing',y[:,1]-y[:,2]),'>',.10)
    for k in (0,2,3,4,5,6,7,8):
        panel.value('persistence own minus '+TIMING[k],c[:,1,3]-c[:,k,3])
        panel.value('Y own minus '+TIMING[k],y[:,1]-y[:,k])
    differences('local removal immediate vs delayed at 512',panel,w[:,:,-1],pol,1,2,True)
    differences('local removal vs delayed signed tape at 512',panel,w[:,:,-1],pol,1,4)
    print('forecast survival first four arms (64), observed')
    print((pr['q'][idx,:,:4,3]>0).mean((0,1)),c[:,:4,3].mean(0))
    print('\nCross-arm strict and tied outcomes on all edited pairs')
    for k,ix in enumerate(selections):
        if not len(ix):continue
        panel,pol,w,c=signals(base,v,ix)
        print('landmark',LAND[k],'n',panel.size)
        print('arm + / −, means of scores(+), scores(−), transition(−→+), at +64 and +512')
        for h in (3,4):
            for site in ('L','C','K','D','mL','mC','mK','mD'):
                i=ALL.index(site+'+');j=ALL.index(site+'-')
                x=w[:,i,h];y=w[:,j,h]
                print((64,512)[h-3],site,decisions(x,pol).mean(0),decisions(y,pol).mean(0),compare(y,x,pol).mean(0))
