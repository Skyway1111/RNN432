"""Longer interventions near the local repeller."""
from brackets import *
from metrics import *

def longer(base,z,pred,actual):
    np.testing.assert_array_equal(pred['i'],actual['i'])
    key=actual['i']
    group=key[:,1]
    panel=Panel(group)
    print('\nP7 near L*. Unique starts',len(group),'forecasts from first qualifying source per start')
    print('Uses source 10, source 11',np.sum(key[:,2]==10),np.sum(key[:,2]==11))
    p=base['p'][np.searchsorted(base['seed'],group)]
    c=actual['c']
    w=actual['w']
    g=actual['g1']
    y=decisions(w[:,:,-1],p[:,None])
    Lwin=(c[:,:,0]==1).astype(float)
    Dwin=(c[:,:,0]==2).astype(float)
    sg=(g[:,:,L]<0).astype(float)
    print('arm, mean |initial ΔL|, gL<0, P(L at end >L*), L-first, D-first, sustained, mean signed scores at +16384')
    for k,arm in enumerate(ARMS):
        print(arm,abs(w[:,k,0,L]-w[:,0,0,L]).mean(),sg[:,k].mean(),
              (w[:,k,-1,L]>STAR).mean(),Lwin[:,k].mean(),Dwin[:,k].mean(),(c[:,k,3]<=H).mean(),y[:,k].mean(0))
    qs=pred['q']
    print('Q forecasts, 4 draws, arms in order',tuple(ARMS[k] for k in FOCUS),'rows L-first, D-first, Y, sustained')
    print(np.stack([(qs[:,:,:,0]==1).mean((0,1)),(qs[:,:,:,0]==2).mean((0,1)),
                    qs[:,:,:,7].mean((0,1)),(qs[:,:,:,3]<=H).mean((0,1))]))
    gap={}
    for x in ('L','C','mL','mD','star','zero'):
        i=ARMS.index(x+'+');j=i+1
        gap[x]=Lwin[:,i]-Lwin[:,j]
        val=panel.value(x+' signed L-first lift',gap[x])
        if x in ('L','mL'):
            bound('P7 long '+x+' lift',val,'>',.15)
        panel.value(x+' signed D-first lift',Dwin[:,i]-Dwin[:,j])
        panel.value(x+' signed sustain lift',(c[:,i,3]<=H).astype(float)-(c[:,j,3]<=H))
        panel.value(x+' signed Y lift',y[:,i,0]-y[:,j,0])
        panel.value(x+' right-direction L-first switch',gap[x]>0)
        panel.value(x+' wrong-direction L-first switch',gap[x]<0)
        panel.value(x+' retained self above L* gap',(w[:,i,-1,L]>STAR).astype(float)-(w[:,j,-1,L]>STAR))
        if x=='L':
            diff=panel.value('L-first lift minus Y lift',gap[x]-y[:,i,0]+y[:,j,0])
            bound('P7 less effect on Y',diff,'>',.05)
        if i in FOCUS:
            k=FOCUS.index(i)
            f=(qs[:,:,k,0]==1).astype(float)-(qs[:,:,k+1,0]==1)
            panel.value(x+' predicted L-first gap',f.mean(1))
            panel.value(x+' observed minus predicted signed gap',gap[x]-f.mean(1))
            panel.value(x+' MAE signed gap',abs(gap[x]-f.mean(1)))
        if x in ('star','zero'):
            frac=panel.value(x+' raw gL negative difference',sg[:,i]-sg[:,j])
            if x=='star':
                bound('P7 centered root gradient',frac,'>',.75)
            else:
                bound('P7 centered zero gradient',abs(frac),'<',.20)
            panel.value(x+' paired disagreement in sign of gL',sg[:,i]!=sg[:,j])
        if x in ('L','mL','star','zero'):
            edits_table(x+' lower to higher at +16384',panel,w[:,j,-1],w[:,i,-1],p,True)
        else:
            print(x,'changes',compare(w[:,j,-1],w[:,i,-1],p).mean(0))
    lift=panel.value('L minus C lift',gap['L']-gap['C'])
    bound('P7 L vs C',lift,'>',.10)
    width=panel.value('star minus zero centered L-first gap',gap['star']-gap['zero'])
    bound('P7 similar route contrasts across centers',abs(width),'<',.20)
