"""Change higher joint moments by redrawing individual near-label observations."""
from fractions import Fraction
from itertools import product

from archive import *
from checks import adam,gradient
from report import estimate

TAGS=['Event','Zero','Full','Round']
COIN=NAMES.index('Coin')


def check_laws():
    rules=[[0,1],[.5],[0,.75,.75],[.25,.25,1]]
    moments=np.array([[np.mean(np.array(row)**h) for h in (1,2,3)] for row in rules])
    assert (moments[:,0]==.5).all() and (moments[-2:,1]==.375).all()
    assert moments[3,2]-moments[2,2]==.0625
    print('latent moments E[L], E[L²], E[L³], Coin Event Zero Full',moments)
    # Condition on both pools. Average Bernoulli masks with exact rational weights.
    for size in range(1,6):
        answer=[]
        for rates in rules:
            out=[Fraction(0)]*3
            for mask in product([0,1],repeat=size):
                q=sum(Fraction(r)**sum(mask)*(1-Fraction(r))**(size-sum(mask)) for r in rates)/len(rates)
                g=3+sum((i+1)*b for i,b in enumerate(mask))
                out=[a+q*g**j for j,a in enumerate(out,1)]
            answer.append(out)
        assert len({row[0] for row in answer})==1 and answer[-1][1]==answer[-2][1]
        if size>=3:
            assert answer[-1][2]!=answer[-2][2]
    print('given paired contributions, exact enumeration 1..5 draws, matched means, matched Zero/Full squares, different cubes at >=3')


def run_one(seed,state,probe=False):
    train,lib=build()
    meta=forecast(state)
    k,p=meta['k'],meta['p']
    data,aux,choose=(rng(seed,v) for v in (1,2,7))
    coins=choices(seed,False)
    n=len(TAGS)+int(probe)
    work=np.tile(state,(n,1,1))
    mode=np.array([COIN],np.int32)
    audit=np.zeros((1,4))
    out=np.empty((CHUNK,1,3,10))
    rates=np.zeros((n,4))
    error=np.zeros(3)
    for t in range(CUT,END,CHUNK):
        x=data.standard_normal((CHUNK,2,B))
        cuts,pools=draws(lib,x,p,aux)
        old,extra=pools[:2].copy()
        z=coins[t-CUT:t-CUT+CHUNK].copy()
        index=choose.integers(3,size=CHUNK)
        values=[np.full(CHUNK,.5),np.where(index==0,0.,.75),np.where(index==2,1.,.25),np.zeros(CHUNK)]
        if probe:
            values.append(z[:,0].copy())
        u=choose.random(cuts[-1])
        counts=np.diff(cuts)
        for i,rate in enumerate(values):
            altered=u<np.repeat(rate,counts)
            pools[1]=np.where(altered[None],extra,old)
            z[:,0]=1 if i==3 else rate!=0
            lib.run(train,t,CHUNK,1,k,mode,x,cuts,pools,z,work[i],out,audit)
            if t==CUT and i==3:
                ordinary=work[i].copy()
                train(t,1,1,x[0],ordinary,np.empty((1,10)),np.zeros((1,2),np.int32))
                first_error=np.max(abs(out[0,0]-ordinary),axis=1)
                assert max(first_error)<1e-13
            rates[i]+=np.array([rate.sum(),rate@rate,altered.sum(),len(altered)])
            if probe:
                l=37
                pre=out[l-1]
                batches=np.tile(x[l],(2,1,1))
                mask=(abs(x[l,0]-x[l,1])<np.tan(np.pi/64)*p*(x[l,0]+x[l,1]))
                batches[1][:,mask]=pools[1,:,cuts[l]:cuts[l+1]]
                grad=gradient(pre[:,0],batches)[:,0]
                grad[0,2+3*k]=grad[1,2+3*k]
                check=adam(pre,grad[:1],grad[:1],t+l)
                error=np.maximum(error,np.max(abs(check-out[l]),axis=(0,2)))
            work[i]=out[-1,0]
    assert max(error)<1e-12 and np.isfinite(work).all()
    return dict(seed=seed,warm=work,late=restore(seed,work),rates=rates,error=error,first_error=first_error)


def pilot():
    check_laws()
    z=dict(np.load(TMP/'dev.npz'))
    build()
    def test(i):
        state=z['state'][i]
        seed=int(z['seed'][i])
        a=run_one(seed,state,True)
        stock=trial(seed,state,['Coin'])
        np.testing.assert_array_equal(a['warm'][-1],stock['warm'][0])
        np.testing.assert_array_equal(a['late'][:,-1],stock['late'][:,0])
        return a
    with ThreadPoolExecutor(2) as pool:
        rows=stack(list(pool.map(test,[0,1])))
        print('Coin replica exact at warm and restored checkpoints; max local autograd error W,m,v',rows['error'].max(0),flush=True)
        tick=time.process_time()
        a=stack(list(pool.map(lambda i:run_one(z['seed'][i],z['state'][i]),range(4))))
        print('CPU/event panel row',(time.process_time()-tick)/4)
        for field in ('warm','late'):
            np.testing.assert_array_equal(np.take(rows[field],range(len(TAGS)),axis=-3 if field=='warm' else -2),a[field][:2])


def collect(limit):
    z=cohort(load('prefix'),'main')
    build()
    def one(i):
        return run_one(z['seed'][i],z['duo'][i,0])
    with ThreadPoolExecutor(2) as pool:
        for i in range(0,limit,8):
            path=TMP/f'event-{i:04}.npz'
            if not path.exists():
                tick=time.process_time()
                save(path,stack(list(pool.map(one,range(i,min(limit,i+8))))),tick)
    z=merge(sorted(TMP.glob('event-[0-9]*.npz')))
    assert len(z['seed'])==limit
    np.savez_compressed(HERE/'event.npz',**z)
    print('event',limit,digest(*z.values()))


def report_events():
    main=load('main')
    q=load('event')
    n=len(q['seed'])
    np.testing.assert_array_equal(main['seed'][:n],q['seed'])
    rates=q['rates'].mean(0)
    print('event panel',n,'raw hash',digest(*q.values()),
          'realized first two L moments and swap frequency',TAGS)
    print(np.column_stack([rates[:,:2]/(END-CUT),rates[:,2]/rates[:,3]]))
    print('Round vs N first-step max W,m,v errors',q['first_error'].max(0))
    paid=[]
    for t,w,base in [(END,q['warm'][:,:,0],main['warm'][:n,COIN,0]),
                     (LAST,q['late'][:,-1],main['late'][:n,-1,COIN])]:
        allw=np.concatenate([base[:,None],w],1)
        quality=np.array([geometry(h)[1] for h in allw.reshape(-1,10)]).reshape(n,len(TAGS)+1,5)
        np.testing.assert_array_equal(sides(allw),quality[:,:,0])
        names=['Coin']+TAGS
        y=(quality[:,:,0]==0).astype(float)
        paid.append(y)
        print(t,names,'bilateral',y.sum(0),'accuracy',quality[:,:,2].mean(0))
        main_w=main['warm'][:n,:,0] if t==END else main['late'][:n,-1]
        stock,swapped,all_new=(sides(main_w[:,[0,NAMES.index('S'),NAMES.index('All')]])==0).astype(float).T
        estimate('Round−N',y[:,4]-stock)
        for name,other in [('Round',y[:,4]),('All',all_new),('S',swapped)]:
            estimate('N vs '+name+' disagreement',other!=stock)
        for a,b in [(0,1),(2,3),(0,2),(0,3)]:
            d=y[:,a]-y[:,b]
            point,lo,hi=estimate(names[a]+'−'+names[b],d)
            print('paired wins/losses',(d>0).sum(),(d<0).sum(),'abs point <.07, CI in ±.08',
                  abs(point)<.07,lo>-.08 and hi<.08)
    print('independent exact geometry',n*2*len(TAGS),'new endpoints, open then close',np.sum(paid[0]>paid[1],0))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','collect','report'])
    parser.add_argument('limit',nargs='?',type=int,default=384)
    args=parser.parse_args()
    if args.stage=='pilot':
        pilot()
    elif args.stage=='collect':
        collect(args.limit)
    else:
        report_events()
