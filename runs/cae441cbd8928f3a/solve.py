"""Find three training courses and two sets of examples in a finite family."""
import argparse

from common import B,H,K,L,ORDERS,ROOT,SPAN,Y,np,pool,run,start
from catalog import CASES,grid,mirror,sets


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--family',choices=('order',*CASES),default='order')
    arg.add_argument('--seed',type=int,default=5591000,help='initialization and shared pool seed')
    arg.add_argument('--weights',type=float,nargs=10,help='replace W0, flat Wi Wh Wo in row order')
    arg.add_argument('--target',type=float,default=Y)
    arg.add_argument('--span',type=int,default=SPAN,help='consecutive successes, 1 for first hit')
    arg.add_argument('--horizon',type=int,default=H,help='at least 1536 updates')
    arg.add_argument('--emit',action='store_true',help='save inputs, labels and W0 in tmp/witnesses.npz')
    args=arg.parse_args()
    if args.horizon<K*L or args.span<1 or not 0<=args.target<=1:
        arg.error('require horizon >=1536, span >=1, target in [0,1]')
    state=start(args.seed)
    if args.weights:
        state[0]=args.weights
    if not np.isfinite(state).all() or abs(state).max()>1e5:
        arg.error('weights must be finite and within the numerical range of the scorer')
    if args.family=='order':
        blocks,ids,letters=K,np.arange(K)[None],'012345'
        routes,inv=ORDERS,np.arange(len(ORDERS))
    else:
        blocks,ids,letters=CASES[args.family][2],sets(args.family),'ABCDEFGHIJKL'
        routes,inv=grid(args.family)
    x=pool(args.seed,k=blocks,horizon=args.horizon+(blocks-K)*L)
    if blocks!=K:
        mirror(x[:blocks*L],blocks)
    result,_,_,_,work,cpu=run(state,x,routes,horizon=args.horizon,target=args.target,span=args.span)
    slack=result[:,1,5].min()
    if slack<=0:
        if (args.span,args.target)!=(SPAN,Y):
            arg.error('some angular error intervals intersect the target, no certified answer')
        from guard import resolve
        _,resolved=resolve(state,x,routes,result[:,1],args.horizon)
        slack=min(resolved,np.min(result[result[:,1,5]>0,1,5],initial=1.))
    obs=result[inv,1]
    t=obs[:,1].astype(int)
    ok=np.flatnonzero(t<=args.horizon)
    misses=np.flatnonzero(t>args.horizon)
    print('family',args.family,'seed',args.seed,'target',args.target,'span',args.span,'H',args.horizon)
    print('W0',*state[0])
    print(len(ok),'successful orders of',len(t),'minimum score slack',slack,
          'updates searched',work,'kernel CPU s',round(cpu,5))
    cases={}
    if len(ok):
        cases['earliest']=ok[t[ok].argmin()]
        cases['latest']=ok[t[ok].argmax()]
    if len(misses):
        cases['miss']=misses[0]
    out={'weights':state[0],'orders':routes[inv],'completion_or_H_plus_one':t}
    def course(kind,q):
        if args.emit:
            head=x[:blocks*L].reshape(blocks,L,B,2)[q].reshape(-1,B,2)
            data=np.concatenate([head,x[blocks*L:]])
            out[kind+'_x']=data
            out[kind+'_class']=data.argmin(2)
        return ''.join(letters[v] for v in q)
    for kind,j in cases.items():
        print(kind,course(kind,routes[inv[j]]),'multiplicity',sum(t==t[j]),
              'single hit',int(obs[j,0]) if obs[j,0]<=args.horizon else 'none',
              'sustained',t[j] if t[j]<=args.horizon else 'none','end accuracy',obs[j,4])
    if len(ids)>1:
        times=t.reshape(len(ids),-1)
        avg=times.mean(1)
        for label,j in (('fast_set',avg.argmin()),('slow_set',avg.argmax())):
            print(label,course(label,ids[j]),'mean capped T',avg[j],'successful orders',
                  sum(times[j]<=args.horizon),'of',times.shape[1])
    if args.emit:
        (ROOT/'tmp').mkdir(exist_ok=True)
        file=ROOT/'tmp'/'witnesses.npz'
        np.savez_compressed(file,**out)
        print(file)


if __name__=='__main__':
    main()
