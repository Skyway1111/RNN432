"""A transient positive readout, the zero-readout pressure and lasting strict choices."""
from forks import *
from metrics import *
from theory import Z

def best_constant(theta,truth):
    # A threshold is observationally distinct only if a row sets a new record.
    records=np.maximum.accumulate(theta,1)
    candidates=np.r_[-np.inf,np.unique(records)]
    best=[(np.inf,None),(np.inf,None)]
    for h in range(0,len(candidates),4096):
        x=candidates[h:h+4096]
        times=np.array([np.searchsorted(v,x,side='right') for v in records])
        err=abs(times-truth[:,None])
        for j,loss in enumerate((np.median(err,0),np.mean(err,0))):
            i=loss.argmin()
            if loss[i]<best[j][0]:
                best[j]=loss[i],x[i]
    return best

def pressure_report(base,z,pred,rv):
    ids=pred['i']
    print('\nP4 first persistent A through 64 while D still negative. 1024-step censor. n',len(ids))
    if not len(ids): return
    i,j=ids[:,:2].T
    live=z['long'][i,j]
    predc=pred['q']
    times=live[:,0]
    truth=live[:,1]
    barrier=live[:,2]
    panel=Panel(ids[:,4])
    quantiles('first D time',times)
    quantiles('first positive D spell length',live[:,9])
    quantiles('persistent D time',truth)
    quantiles('clock gD(0)<0',barrier)
    quantiles('persistent minus first',truth-times)
    quantiles('persistent minus clock',truth-barrier)
    quantiles('theta at first',live[:,12])
    quantiles('theta at sustained',live[:,13])
    print('count transient, repeats, never D, no sustained D, no barrier',np.sum(times<truth),
          np.sum(live[:,8]>1),np.sum(times>1024),np.sum(truth>1024),np.sum(barrier>1024))
    print('premise violations at first/lasting, past states',live[:,14:17].sum(0))
    test=(times<barrier)&(barrier<truth)&(truth<=1024)
    bound('P4 clock between first and lasting',panel.value('correct ordering',test),'>',.75)
    med=panel.med('barrier absolute lag',abs(barrier-truth))
    bound('P4 median absolute lag',med,'<',12)
    for name,k in zip(('varying','theta>0','>1/3','>.45509','>.50','>1'),range(2,8)):
        err=abs(live[:,k]-truth)
        panel.value(name+' mean absolute lag',err)
        r=panel.med(name+' median absolute lag',err)
        if k in (3,7):
            bound('P4 median advantage over '+name,r-med,'>',6)
    if 'theta' in z:
        print('best fixed θ optimized on held traces, median and mean absolute lag',best_constant(z['theta'][i,j],truth))
    print('These crossing clocks use evolving native states. Prospective at P4 cut instead:')
    for k,name in enumerate(('first D','persistent D','pressure passes')):
        fc=np.median(predc[:,:,k],1)
        panel.value(name+' median forecast MAE',abs(fc-live[:,k]))
        panel.value(name+' common in-sample median MAE',abs(np.median(live[:,k])-live[:,k]))
        panel.value(name+' signed mean forecast error',predc[:,:,k].mean(1)-live[:,k])
    order=(predc[:,:,0]<predc[:,:,2])&(predc[:,:,2]<predc[:,:,1])&(predc[:,:,1]<=1024)
    print('predicted P(order), observed, Brier',order.mean(),test.mean(),np.mean((order.mean(1)-test)**2))
    if 'window' in z:
        for k,name in enumerate(('first D','lasting D','barrier')):
            mask=(live[:,k]>0)&(live[:,k]<1024)
            if not mask.any():continue
            win=z['window'][i[mask],j[mask],k]
            x=win[:,1,0].copy()
            zhat=zero_pressure(x)
            x[:,D]=0
            exact=moments(x,True)[0][:,D]*Z/(-x[:,A])
            g1=10*(win[:,1,1,D]-.9*win[:,0,1,D])
            g2=10*(win[:,2,1,D]-.9*win[:,1,1,D])
            print(name,'n, mean gD0 proxy, polar, abs diff, sign match, positive polar',
                  len(x),zhat.mean(),exact.mean(),abs(zhat-exact).mean(),np.mean(zhat*exact>0),np.mean(exact>0))
            print('positive native gradient into and out of crossing, incoming momentum <0, leave D>0',
                  np.mean(g1>0),np.mean(g2>0),np.mean(win[:,0,1,D]<0),np.mean(win[:,2,0,D]>0))
            panel2=Panel(ids[mask,4])
            panel2.value(name+' literal gradient opposes positive D on next update',g2>0)
            if k<2:
                poles=base['p'][np.searchsorted(base['seed'],ids[mask,4])]
                edits_table(name+' immediate before → after',panel2,win[:,0,0],win[:,1,0],poles,True)
    print('\nP4 fresh forks pre-θ threshold. Ignore C only for readout for 96 steps, restore.')
    if not len(rv['i']):return
    idx=rv['i'];group=np.repeat(idx[:,4],2);panel=Panel(group)
    print('number of landmarks',len(idx),'starts',panel.n,'fresh paired futures',panel.size)
    w=rv['w'].reshape(-1,len(CROSS),7,8)
    c=rv['c'].reshape(-1,len(CROSS),8)
    p=base['p'][np.searchsorted(base['seed'],group)]
    dose=rv['dose'].reshape(-1,len(CROSS),96)
    scale=np.array([1,SQ2,SQ2,SQ2,1,1,SQ2,SQ2])
    dose=dose*scale[None,:,None]
    for k in (2,3,4,5):
        np.testing.assert_allclose(abs(dose[:,1]),abs(dose[:,k]),rtol=1e-13,atol=1e-13)
    print('matched raw 10-parameter gradient corrections, signed total and temporal L2',
          dose.sum(-1).mean(0),np.linalg.norm(dose,axis=2).mean(0))
    y=support(w).astype(float)
    print('arm, mean D clocks (never=1025), number of positive spells, positive updates through 95, negative A, first θ>1, first A<0<D, L<1; mean Y at [0,16,64,96,192,512,1024]')
    for k,name in enumerate(CROSS):
        print(name,c[:,k].mean(0),y[:,k].mean(0))
        print('median clock',np.median(c[:,k,:2],0),'accuracy, strict and ties at release',decisions(w[:,k,3],p).mean(0))
    delay=c[:,1,1]-c[:,0,1]
    bound('P4 C0 median delay',panel.med('sustained D delay',delay),'>',30)
    damage=y[:,0]-y[:,1]
    bound('P4 C0 Y drop',panel.value('N−C0 at +96',damage[:,3]),'>',.6)
    bound('P4 C0 recovery',abs(panel.value('N−C0 at +192',damage[:,4])),'<',.15)
    for k in (2,3,4,5,6,7):
        effect=panel.value(CROSS[k]+'−C0 Y at +96',y[:,k,3]-y[:,1,3])
        panel.value(CROSS[k]+'−C0 Y at +192',y[:,k,4]-y[:,1,4])
        if k in (3,4):
            bound('P4 larger than '+CROSS[k],effect,'>',.4)
    for step in (3,4,6):
        edits_table('C0 → native at '+str([0,16,64,96,192,512,1024][step]),panel,
                    w[:,1,step],w[:,0,step],p,True)
