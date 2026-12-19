import numpy as np

from geometry import changes,regions
from model import A,B,C,K,L,J,D,E,WARM,T0
from trial import NATURAL,TIMED,PAIR,FACTORS,POS
from predict import SWAPS,FIELDS
from stats import row,cond,quantile,decision,decisions,changed


def contrast(label,x,y,criterion='',acc=''):
    row(label+' Y',x[:,:,0]-y[:,:,0],criterion)
    for i,name in enumerate((' acc0',' acc1',' strict correct',' tie'),1):
        row(label+name,x[:,:,i]-y[:,:,i],acc if i<3 else '')


def intervention(a,v,score):
    p=a['p']
    t=a['stop']
    h=a['info'][:,2]
    delay=np.where(a['late']==1,h,0)
    d=a['info'][:,3]
    y=decision(v['tw'],p)
    print('\nP3 calendar interventions at cut+512')
    decisions(TIMED,y[:,:,:,0])
    print('At warmup, only five long calendar arms')
    decisions(TIMED[:5],y[:,:,:5,1])
    x,z=y[:,:,0,0],y[:,:,1,0]
    contrast('P3 R−O +512',x,z,'>.50 lo>.35','>.12')
    row('P3 original Y criterion',x[:,:,0]-z[:,:,0],'>.15 lo>0')
    for j in (1,2):
        row('P3 original acc'+str(j-1),x[:,:,j]-z[:,:,j],'>.04')
    for i in [0,1]:
        mask=(a['late']==i)[:,None]
        print('R later?',i,'n',mask.sum())
        cond('P3 order-specific Y gap '+str(i),x[:,:,0]-z[:,:,0],mask,'>.32')
        row('R−O stream '+str(i+1)+' Y',x[:,i,0]-z[:,i,0])
    for j,name in enumerate(TIMED[2:],2):
        rule='>.20' if name=='F' else '>.30' if name in ('middle','Rmask','Rkick','other','self') else ''
        row('P3 R−'+name+' +512',x[:,:,0]-y[:,:,j,0,0],rule)
    contrast('P3 R−O W',y[:,:,0,1],y[:,:,1,1],'>.20')
    contrast('P3 R−N W',y[:,:,0,1],score[:,:,0,1])
    contrast('P3 R−F W',y[:,:,0,1],y[:,:,2,1])
    for q in (0,1):
        print('O to R transitions','W' if q else '+512')
        tr=changed(v['tw'][:,:,1,q],v['tw'][:,:,0,q],p)
        for j in (3,6):
            row('P3 fraction involving tie, rule '+str(int(j==6)),tr[:,:,j]-tr[:,:,0],
                '>.90' if q==0 else '',tr[:,:,j])
        for j,n in enumerate(['strict flips','tie removed','tie created','changed rule0','fix0','damage0',
                              'changed rule1','fix1','damage1']):
            row(n,tr[:,:,j])
    print('N to R transitions at W')
    changed(v['nw'][:,:,0,1],v['tw'][:,:,0,1],p)
    print('Direct edits at pulse time (native to edited before any gradient update)')
    for j in (0,1):
        changed(v['onsets'][:,:,j,0],v['kicks'][:,:,j],p)
    print('Cost and first-event rival. R, O delay from cut')
    quantile('R delay',delay)
    quantile('O delay',h-delay)
    quantile('Onset physical dose',d)
    quantile('R absolute update',t+delay)
    quantile('F waiting, censored W+1',v['ne'][:,:,0,0])
    print('F eligible by W−512',v['Fvalid'].sum(),'of',v['Fvalid'].size)
    row('F eligibility',v['Fvalid'])
    both=v['te'][:,:,:,9]
    valid=v['Fvalid']
    cond('R own+512 on F eligible',both[:,:,0],valid)
    cond('O own+512 on F eligible',both[:,:,1],valid)
    cond('F own+512 on F eligible',both[:,:,2],valid)
    cond('Fmask own+512 on F eligible',both[:,:,3],valid)
    cond('P3 R−F own+512 improvement over waiting',both[:,:,0]-both[:,:,2],valid,'lo>0')
    cond('P3 R−F earlier delivery, steps',v['ne'][:,:,0,0]-delay[:,None],valid)
    print('timed arms mean applied gA correction: sum, L1, L2, peak')
    for name,w in zip(TIMED,v['cost'].mean((0,1))):
        print(f'{name:12s}',w)
    return y


def transfer(screen,blind,bp,a,v,score,y):
    print('\nU unselected consecutive starts. Stage 5 separate ordinary suffix.')
    i=screen['blind']
    u=screen['seed'][i]
    assert np.array_equal(blind['seed'],u) and np.array_equal(bp['seed'],u)
    p=screen['p'][i]
    s=screen['base'][i,0]
    terminal=decision(blind['terminal'],p)
    decisions(['U W'],terminal[:,None])
    eligible=(s[:,A]>0)&(s[:,D]<0)&(s[:,E]<0)
    entered=screen['take'][i]
    print('n, eligible at 1536, qualified',len(u),eligible.sum(),entered.sum())
    print('U A<0 already at 1536 (counted as episode at lag zero)',(s[:,A]<0).sum())
    for name,mask in [('all',np.ones(len(u),bool)),('aligned',eligible),('trigger elsewhere',entered)]:
        obs=terminal[:,0]
        repeat=blind['clock'][:,10]>=2
        prob=(bp['samples'][:,:,-1]==3).mean(1)
        pr=(bp['samples'][:,:,10]>=2).mean(1)
        cond(name+' Y',obs,mask)
        cond(name+' repeat',repeat,mask)
        cond(name+' field Y Brier',(prob-obs)**2,mask)
        cond(name+' field repeat Brier',(pr-repeat)**2,mask)
        cond(name+' sign A<0 predicts Y Brier',((s[:,A]<0)!=obs),mask)
        cond(name+' |T1 error|',abs(np.median(bp['samples'][:,:,0],1)-blind['clock'][:,0]),mask)
        if mask.any():
            print('predicted Y, repeat and observed T1, T2, Y n',name,prob[mask].mean(),pr[mask].mean(),
                  (blind['clock'][mask,0]<=WARM-T0).sum(),repeat[mask].sum(),obs[mask].sum(),mask.sum())
            hit=mask & (blind['clock'][:,0]<=WARM-T0)
            cond(name+' repeat | reached A<0',repeat,hit)
            cond(name+' sole | reached A<0',1-obs,hit)
            cond(name+' Y Brier gain vs constant',(obs-obs[mask].mean())**2-(prob-obs)**2,mask)
            cond(name+' repeat Brier gain vs constant',
                 (repeat-repeat[mask].mean())**2-(pr-repeat)**2,mask)
    # U policy = screen using the independent stage 4 branch, common stage 1/2 futures,
    # and no action outside the trigger. Its contrast is identically zero for those starts.
    subset=np.flatnonzero(np.isin(a['seed'],u))
    assert np.array_equal(u[entered],a['seed'][subset])
    row('U qualification',entered)
    spent=np.where(screen['stop'][i]==0,T0,np.minimum(abs(screen['stop'][i]),15848))
    print('U screening updates total, mean, per trigger',spent.sum(),spent.mean(),
          spent.sum()/entered.sum() if entered.any() else None)
    print('Absolute changes across U if no-op elsewhere. Distinct from unedited stage 5 path.')
    for name,ref,q in [('N at +512',score[:,:,0,0],0),('O at +512',y[:,:,1,0],0),
                       ('N at W',score[:,:,0,1],1),('O at W',y[:,:,1,1],1),('F at W',y[:,:,2,1],1)]:
        diff=np.zeros((len(u),2,9))
        diff[entered]=(y[:,:,0,q]-ref)[subset]
        for j,metric in enumerate(('Y','accuracy0','accuracy1','strict correct')):
            row('U R−'+name+' '+metric,diff[:,:,j])
    print('U no-op included: expected shifted coordinates per start and masking steps',
          entered.mean(),128*entered.mean())


def late(v,a):
    keep=v['late'].any(axis=(1,2,3))
    print('\nOrdinary continuation from W through 32768 n',keep.sum())
    if not keep.any():
        return
    assert (np.flatnonzero(keep)==np.arange(keep.sum())).all()
    names=(*NATURAL[:5],'R','O','F')
    x=decision(v['late'][keep],a['p'][keep])
    decisions(names,x)
    for j,k in [(1,0),(2,0),(3,0),(3,4),(5,6),(5,7),(5,0)]:
        contrast('late '+names[j]+'−'+names[k],x[:,:,j],x[:,:,k])
    print('Late O→R changes')
    changed(v['late'][keep,:,6],v['late'][keep,:,5],a['p'][keep])


def order_confidence(a,v,pr):
    print('\nP4 growing mode and field predictions, paired relative data')
    d=a['info'][:,3]
    r=pr['prediction']
    data=v['pair']
    near=v['onsets']
    print('Predicted C at onset vs actual. R then O.')
    print('A, C, positive C, mC<0, first16 positive C fraction and mean')
    print(near[:,:,:,0,A].mean((0,1)),near[:,:,:,0,C].mean((0,1)),(near[:,:,:,0,C]>0).mean((0,1)),
          (near[:,:,:,1,C]<0).mean((0,1)),data[:,:,:,0,8].mean((0,1)),data[:,:,:,0,7].mean((0,1)))
    print('By order 0=R earlier, 1=R later')
    for j in (0,1):
        ix=a['late']==j
        if ix.any():
            print(j,'C positive, mean C positive over first16, Y', (near[ix,:,:,0,C]>0).mean((0,1)),
                  data[ix,:,:,0,8].mean((0,1)),data[ix,:,:,0,9].mean((0,1)))
    print('predicted field C positive', (pr['onset'][:,:,:,0,C]>0).mean((0,1)))
    print('fraction both arms enter at kick',np.all(near[:,:,:,0,A]<d[:,None,None],axis=-1).mean())
    grid=['x.85','x.95','both','x1.05','x1.2','x1.4','x1.8','x2.5']
    ids=[PAIR.index(name) for name in grid]
    act=data[:,:,:,ids,2].astype(bool)
    doses=d[:,None,None,None]*FACTORS
    cut=r[:,:,0,:,:9]
    actual=v['frontier']
    pre=[]
    print('P(A negative through 64) fraction R and O by dose',act.mean((0,1)))
    for j,name in enumerate(FIELDS):
        if j<7:
            raw=np.maximum(cut[:,:,:,j],cut[:,:,:,4])
            informed=np.maximum(actual[:,:,:,j],actual[:,:,:,4])
            alternate=(doses>informed[:,:,:,None])
        else:
            raw=np.where(cut[:,:,:,j]*(1 if j==7 else -1)>0,cut[:,:,:,4],np.inf)
            signal=near[:,:,:,0,C]>0 if j==7 else near[:,:,:,1,C]<0
            alternate=(doses>near[:,:,:,0,A,None])&signal[:,:,:,None]
        chance=(doses>raw[:,:,:,None]).mean(1)
        ok=(chance[:,None]>=.5)==act
        pre.append(ok.astype(float))
        print(name,'pre-cut correct, informed correct, Brier',ok.mean(),(alternate==act).mean(),
              ((chance[:,None]-act)**2).mean())
        if j==0:
            print('projected probability by dose',chance.mean(0))
    row('P4 projected A64 grid hits',pre[0],'>.78')
    for j,name in enumerate(FIELDS[1:],1):
        row('P4 hit advantage over '+name,pre[0]-pre[j],'>.06' if j in (1,3) else '')
    print('Relative Y field means, observations, Brier for R O')
    pred_y=r[:,:,:,:,18].mean(1)
    ids=[PAIR.index(name) for name in SWAPS]
    obs_y=np.transpose(data[:,:,:,ids,9],(0,1,3,2))
    err=(pred_y[:,None]-obs_y)**2
    for j,name in enumerate(SWAPS):
        print(name,pred_y[:,j].mean(0),obs_y[:,:,j].mean((0,1)),err[:,:,j].mean((0,1)))
    row('P4 field pooled Y Brier',err,'<.15')
    row('P4 field Y hit',((pred_y[:,None]>=.5)==obs_y))
    row('P4 separate arm constants−field Brier',(obs_y-obs_y.mean((0,1)))**2-err)
    row('P4 first projected F at cut+512 Brier',
        (pr['first'][:,:,3].mean(1)[:,None]-((v['tw'][:,:,2,0,D]>0)&(v['tw'][:,:,2,0,A]<0)))**2)
    print('actual relative endpoints by arm, R then O: Y, uninterrupted16, uninterrupted64, A64<−.01, nA')
    for j,name in enumerate(PAIR):
        z=data[:,:,:,j,:].mean((0,1))
        print(f'{name:13s}',z[:,[9,1,2,3,10]].T.ravel())
    get=lambda name:data[:,:,:,PAIR.index(name),9]
    gap=lambda name: get(name)[:,:,0]-get(name)[:,:,1]
    row('P4 Y mC O−R',-gap('mC'),'>.20')
    row('P4 Y C+mC O−R',-gap('C+mC'),'>.50')
    row('P4 Y mC vs C difference in O−R',gap('C')-gap('mC'),'>.25')
    row('P4 Y A+mA R−O',gap('A+mA'),'>.45')
    for name,rule in [('noCross','>.45'),('noC','>.12'),('freeze','>.25'),
                      ('clearC',''),('clear',''),('mOnly',''),('vOnly','')]:
        row('P4 R−'+name,get('both')[:,:,0]-get(name)[:,:,0],rule)
    row('P4 O mC transfer lost with g_C removed',
        ((get('mC')-get('both'))-(get('mCnoC')-get('noC')))[:,:,1],'>.12')
    mask=(near[:,:,:,0,C]<0).all(2)
    cond('Both C negative, triggered R−O Y',gap('both'),mask)
    print('Both C negative n',mask.sum())
    print('mC force transfer without a live g_C may exploit accumulated moments and direct C drift.')


def dose_report(a,v):
    print('\nP5 supplementary matched dose tests')
    r=v['pair']
    def gap(name,k=9):
        z=r[:,:,:,PAIR.index(name),k]
        return z[:,:,0]-z[:,:,1]
    for i in ('sourceL','sourceK'):
        row('P5 swap O−R vs '+i+' uninterrupted64',gap(i,2)-gap('swap',2),'>.70 lo>0')
        row('P5 swap O−R vs '+i+' on Y',gap(i)-gap('swap'),'>.48 lo>0')
    row('P5 sign−magnitude difference O−R',gap('amplitude')-gap('sign'))
    row('P5 same depth R−O',gap('sameDepth'),'>.40')
    print('Relative energy: removed own L2,L1, C-transfer extra L2, min-dose L2, peak, first16 L2,')
    print('swap total L2, signed A and C at onset, B+ and K+ matched L2')
    print(v['pe'].mean((0,1)))
    assert np.array_equal(v['pe'][:,:,0,-2:],v['pe'][:,:,1,-2:])
    for j in range(2):
        quantile('Raw masked correction L2 '+('R','O')[j],v['pe'][:,:,j,0])
    print('Exact angular decisions at 512, R and O pairs. Coupled equal-norm arms have spillover on B or K.')
    m=decision(v['pw'],a['p'])
    for j in (0,1):
        print(('R','O')[j])
        decisions(POS,m[:,:,j])
    assert np.array_equal(m[...,0],r[:,:,:,[PAIR.index(k) for k in POS],9])
    ids=[POS.index(k) for k in ('B+','B-','K+','K-')]
    d=m[:,:,0]-m[:,:,1]
    row('P5 equal raw norm mean Y gap',d[:,:,ids,0],'>.40 lo>.20')
    for i in (1,2):
        row('P5 equal raw norm mean acc'+str(i-1),d[:,:,ids,i],'>.10')
    for j in (0,1):
        row('P5 same min on A Y '+('R','O')[j],r[:,:,j,PAIR.index('matched'),9],'<.10')
    row('P5 sameR Y gap',gap('sameR'),'<.28')
    row('P5 local Y gap',gap('both'),'>.50')
    row('P5 sameR 64 continuous gap',gap('sameR',2),'>.35')
    row('P5 raw16 O−R Y',-gap('raw16'),'>.10')
    row('P5 raw16 R−O first 16 continuous',gap('raw16',1),'>.35')
    repeat=r[:,:,:,PAIR.index('raw16'),10]>1
    row('P5 raw16 O−R repeat',repeat[:,:,1].astype(float)-repeat[:,:,0],'>.30')
    for name in ('both','swap','B+','K-','sameR','sameO','raw16','raw32'):
        print(name,'O→R')
        index=POS.index(name)
        z=changed(v['pw'][:,:,1,index],v['pw'][:,:,0,index],a['p'])
        contrast(name+' R−O',m[:,:,0,index],m[:,:,1,index])
        np.testing.assert_allclose(z[:,:,[4,7]]-z[:,:,[5,8]],d[:,:,index,1:3],atol=2e-14)
    for name in ('raw16','raw32','sameR'):
        w=r[:,:,:,PAIR.index(name)]
        print(name,'repeat by 16, min A by 16, Y among O with repeat by 16')
        print((w[:,:,:,11]<=16).mean((0,1)),w[:,:,:,12].mean((0,1)))
        cond(name+' O Y | repeat by 16',w[:,:,1,9],w[:,:,1,11]<=16)
