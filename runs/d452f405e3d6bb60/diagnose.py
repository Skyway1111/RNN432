"""Post hoc analyses of adverse link signs, using only already saved P1–P6 arrays."""
from native import *


def diagnose():
    print('Exploratory after opening. First sign reversal, C=Rkj, at +512, warmup and 5D forecast.')
    for label in ['main','ordinaryN','moreN','ordinaryNZ','selectedN']:
        if label=='main':
            x,e,f=agenda(HERE)
            y=load(HERE/'event.npz')
            y['post']=y['land'][:,-1]
            f['win']=f['win'][:,0]
            names=NAMES
            masked=0
            A=role(y['land'][:,:,3],x)[0]
            err=f['tau'][:,3]-y['tau'][:,3]
            print('Large c4 errors. seed, C, predicted tau, observed tau, A>=0 at saved relative times',LAND)
            for i in np.flatnonzero(abs(err)>50):
                c=canonical(e['state'][i],x['j'][i],x['p'][i])[0,1]
                print(x['seed'][i],c,f['tau'][i,3],y['tau'][i,3],(A[i]>=0).astype(int))
            print('error sum abs, in large cases',abs(err).sum(),abs(err[abs(err)>50]).sum())
        else:
            x,_=cohort(label,HERE)
            e=load(HERE/f'{label}_stop.npz')
            ix=e['t']<=WARM-512
            x,e=[{k:v[ix] for k,v in a.items()} for a in (x,e)]
            f=load(HERE/f'{label}_forecast.npz')
            y=load(HERE/f'{label}_out.npz')
            names=KEYS
            masked=7
        z=np.stack([canonical(s,j,p) for s,j,p in zip(e['state'],x['j'],x['p'])])
        a,c,l,j,d,b,k,ee=z[:,0].T
        after=role(y['post'][:,masked],x)[0]
        arms=[names.index(i) for i in ['f0','d-12','d12','atc0','atcL']]+[masked]
        wins=point(y['warm'][:,arms])[:,:,0]==0
        pos=point(y['post'][:,arms])[:,:,0]==0
        print(label,'total,C negative, A>0 at 512',len(z),sum(c<0),sum(after>0),'arms',*[names[i] for i in arms])
        for key,mask in [('negative C',c<0),('positive C',c>0),('negative D',d<0),('positive D',d>0),
                          ('both negative',(d<0)&(c<0)),('h* 384',f['h']==384),('interior',(f['h']>1)&(f['h']<384))]:
            if not mask.any():continue
            print(key,sum(mask),'median A,C,D',np.median(z[mask,0][:,[0,1,4]],0),'h=384',sum(f['h'][mask]==384),
                  '5D',f['win'][mask][:,arms].sum(0),'post',pos[mask].sum(0),
                  'warm',wins[mask].sum(0),'A>0 after 512',sum(after[mask]>0))
        print('all arms forecast hits post and warm, six shown arms post differs from warm',
              (f['win']==(point(y['post'])[:,:,0]==0)).mean(),
              (f['win']==(point(y['warm'])[:,:,0]==0)).mean(),(pos!=wins).mean())
        if label=='main':
            for key,mask in [('U',x['branch']==0),('D',x['branch']==1),('negative C',c<0),('positive C',c>0),
                             ('h* 384',f['h']==384),('interior',(f['h']>1)&(f['h']<384))]:
                stat('exploratory '+key+' warm gap',wins[mask,2]*1.-wins[mask,1])
    print('Onset mask while C<0 pushes A toward positive for a common H>0. No claim about stored moments.')


def wedges(w,p):
    # Reorient X,Y. Index 0 is the incumbent in this system. Its correct sector is Y>X.
    w=w.copy()
    w[:2]*=p
    if p<0:w[6:]=w[6:].reshape(2,2)[::-1].ravel()
    rows,stats=geometry(w)
    cuts=np.array([0.,.125,.25,.5,.75,.875,1.])
    z=np.zeros((6,3))
    left=0.
    for right,sign,truth in rows:
        mass=np.maximum(0,np.minimum(right,cuts[1:])-np.maximum(left,cuts[:-1]))
        z[:,1 if sign==0 else 0 if (sign>0)==truth else 2]+=mass
        left=right
    np.testing.assert_allclose(z.sum(0),stats[[4,1,5]],atol=1e-14)
    return z


def sectors():
    print('Exploratory sector counts, entries are fractions of all inputs, NOT conditional on wedge.')
    print('columns Y<X<0, X<Y<0, X<0<Y, Y<0<X, 0<Y<X, 0<X<Y. First, fourth and fifth require the new answer.')
    panel,e,f=agenda(HERE)
    q=load(HERE/'event.npz')
    z=load(HERE/'base.npz')
    from link import TREAT,sets_at
    x,_,_=sets_at(HERE)
    r=load(HERE/'link_out1.npz')
    def show(name,w,p):
        y=np.stack([wedges(v,s) for v,s in zip(w,p)])
        for key,u in zip(['strict correct','tie','strict wrong'],y.mean(0).T):print(name,key,u)
        return y[:,:,0]
    for label in ['N','F','FQ','FA','Z']:
        show(label,z['w'][:,13,list(BASE).index(label)],panel['p'])
    for stage,w,p,names,pair in [
        ('main release',q['release'],panel['p'],NAMES,['d-12','d12']),
        ('main +512',q['land'][:,-1],panel['p'],NAMES,['d-12','d12']),
        ('main warm',q['warm'],panel['p'],NAMES,['d-12','d12']),
        ('main late',q['end'],panel['p'],NAMES,['d-12','d12']),
        ('natural +512',r['land'][:,-1],x['p'],TREAT,['mask','flip']),
        ('natural warm',r['warm'],x['p'],TREAT,['mask','flip'])]:
        left,right=[show(stage+' '+arm,w[:,names.index(arm)],p) for arm in pair]
        gain=(right-left).reshape(len(p),6)
        group(stage+' gain in strict correct mass',{'Y<X (new)':gain[:,[0,3,4]].sum(1),
              'Y>X (incumbent)':gain[:,[1,2,5]].sum(1)})


def policy():
    from link import FIRST,TREAT
    print('Exploratory effect on all ordinary starts. Take no action outside P7 eligibility, giving exact zero paired effect.')
    seeds=load(HERE/'link_prefix.npz')['seed']
    for stage in (1,8):
        z=load(HERE/f'link_out{stage}.npz')
        idx=z['seed']-FIRST
        np.testing.assert_array_equal(seeds[idx],z['seed'])
        scores=point(z['warm'])
        a,b=scores[:,TREAT.index('flip')],scores[:,TREAT.index('native')]
        delta=np.zeros((len(seeds),5))
        delta[idx]=np.column_stack([np.ones(len(idx)),(a[:,0]==0)*1.-(b[:,0]==0),a[:,2:5]-b[:,2:5]])
        group('P7 all starts stage '+str(stage),dict(zip(['trigger','both','first-index accuracy',
              'other-index accuracy','strict correct'],delta.T)))


if __name__=='__main__':
    diagnose()
    sectors()
    policy()
