"""Frozen assignment rankings, with all repetitions clustered by initialization."""
from partner import *
from paired import Table,signs


def report():
    f=load(FROZEN)
    z=load(ROOT/'partner_obs.npz')
    np.testing.assert_array_equal(f['mask'],z['mask'])
    np.testing.assert_array_equal(z['arms'],PAIR)
    np.testing.assert_array_equal(f['arms'],FORECAST)
    n=len(f['mask'])
    t=Table(n,BOOT+30)
    row=np.arange(n)
    slot=f['slot']
    polarity=colors(f['mask'])
    low,high=f['low'],f['high']
    obs=z['data'].mean(0)
    def directed(x,j,k):
        a,b=x[:,:,2*j,k],x[:,:,2*j+1,k]
        return np.where(polarity>0,a,b),np.where(polarity>0,b,a)
    def effect(x,j=0,k=0):
        a,b=directed(x,j,k)
        return a-b
    def at(x):return x[row,:,slot]
    def sides(x):return x[row,low,slot],x[row,high,slot]
    def contrast(x):
        a,b=sides(x)
        return b-a
    front=effect(f['data'])
    np.testing.assert_array_equal(np.ptp(front,1).argmax(1),slot)
    np.testing.assert_array_equal(at(front).argmin(1),low)
    np.testing.assert_array_equal(at(front).argmax(1),high)
    a,b=sides(front)
    eligible=(a<0)&(b>0)
    print('P4 partners, trials n',TRIALS,n,'all changes in native probability')
    print('selected slot count',np.bincount(slot,minlength=10),'straddles',eligible.sum())
    print('train draw probes',digest(z['x']),'selected W digest',digest(z['w']))
    for k,measure in enumerate(('choice','hit')):
        for j in range(len(PAIR)//2):
            name=measure+' '+PAIR[j*2]+'−'+PAIR[j*2+1]
            certain=k==0 and j==0
            y=effect(obs,j,k)
            u,v=sides(y)
            t.add(name+' low',u,upper=0 if certain else np.inf)
            t.add(name+' high',v,0 if certain else -np.inf)
            bound=.01 if certain else 0 if j==0 or (k==0 and j==1) else -np.inf
            t.add(name+' high−low',v-u,bound)
            t.add(name+' correct order',signs(1,v-u),.8 if certain else -np.inf)
            t.add(name+' both signs unconditional',(u<0)&(v>0))
            t.ratio(name+' both signs when predicted',eligible&(u<0)&(v>0),eligible,.55 if certain else -np.inf)
            target,other=directed(obs,j,k)
            t.add(name+' fixed 13/18 high−low',contrast(target),.003 if certain else -np.inf)
            t.add(name+' fixed 5/18 high−low',contrast(other),upper=-.003 if certain else np.inf)
            t.add(name+' assignment 1−0',at(y)[:,1]-at(y)[:,0])
            if j==0:
                for l,mode in enumerate(('full','row','label')):
                    x=effect(f['data'],l,k)
                    x0=at(effect(f['data'],l,0))
                    got=at(y)[row,x0.argmax(1)]-at(y)[row,x0.argmin(1)]
                    t.add(name+' realized from '+mode,got)
                    t.add(name+' full minus '+mode+' realized',v-u-got)
                    t.add(name+' sign all '+mode,signs(x,y))
                    t.ratio(name+' relative MSE all '+mode,(x-y)**2,y*y)
                    t.ratio(name+' relative MSE range '+mode,(contrast(x)-contrast(y))**2,contrast(y)**2)
                    # Remove fixed own-slot and start effects exactly.
                    def centered(x):return x-x.mean(1,keepdims=True)
                    t.ratio(name+' MSE within slot '+mode,centered(x-y)**2,centered(y)**2)
                    t.add(name+' sign within slot '+mode,signs(centered(x),centered(y)))
                t.add(name+' predicted high−low',contrast(effect(f['data'],0,k)))
                t.add(name+' predicted minus observed',contrast(effect(f['data'],0,k))-contrast(y))
                t.ratio(name+' range calibration',v-u,contrast(effect(f['data'],0,k)))
        t.add(measure+' excess range of v over m',contrast(effect(obs,0,k)-effect(obs,2,k)),.007 if not k else -np.inf)
    y=effect(obs)
    u,v=sides(y)
    t.add('predicted low',a)
    t.add('predicted high',b)
    t.add('predicted straddle',eligible)
    for r in range(TRIALS):
        r0=effect(z['data'][r])
        t.add(f'trial {r} contrast',contrast(r0))
        t.add(f'trial {r} order',signs(contrast(r0),1))
        rr=effect(z['data'][(r+1)%TRIALS])
        t.add(f'trial {r} vs next order',signs(contrast(r0),contrast(rr)))
        t.add(f'trial {r} vs next effect signs',signs(r0,rr))
    t.report()
    print('largest predicted, worst observed then largest misses. seed 1-based slot, oriented masks, low high forecasts, low high observations, three observed ranges')
    for i in np.r_[(b-a).argsort()[-3:],(v-u).argsort()[:3],(v-u-b+a).argsort()[:3]]:
        def mask(k):
            m=int(f['mask'][i,k])
            return m if (m>>int(slot[i]))&1 else 1023-m
        print(i+SEED,slot[i]+1,mask(low[i]),mask(high[i]),np.round([a[i],b[i],u[i],v[i],
            *[contrast(effect(r))[i] for r in z['data']]],6))


if __name__=='__main__':report()
