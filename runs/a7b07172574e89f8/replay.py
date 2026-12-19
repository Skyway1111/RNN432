"""Recreate decisive forecasts and paired interventions from prefixes."""
from audit import *
from jobs import inputs
import forks
import finite
import late
import brackets
import screen

def check_row(out,k,ref):
    for name,x in out.items():
        np.testing.assert_array_equal(x,ref[name][k],err_msg=name)

def replay():
    base,z,u,fc=[load(ROOT/(p+'.npz')) for p in ('screen','observe','blind','forecast')]
    check()
    obs=inputs(base,'observe')
    # First qualifying prefix and first actual examples of each route and pressure condition.
    picks={0,len(obs)-1}
    for code in (1,2):
        q=np.where(z['clock'][:,:,0]==code)[0]
        if len(q): picks.add(int(q[0]))
    for key in (0,1,2,6):
        q=np.where(z['land'][:,:,key]<=H)[0]
        if len(q): picks.add(int(q[0]))
    from az.tiny import initial
    for k in sorted(picks):
        job=obs[k];seed=job[0]
        ix=np.searchsorted(base['seed'],seed)
        flat=initial(seed)
        check_row(screen.entry((seed,flat,base['u'][ix])),ix,base)
        if not base['u'][ix]:
            assert screen.prefilter(flat[None])[0]
        print('prefix',seed,'target',job[1],flush=True)
        check_row(forecast(job),k,fc)
        row,entries=observe(job)
        check_row(row,k,z)
        np.testing.assert_array_equal(entries,z['entry'][z['entry'][:,0]==seed])
        print('reproduced frozen forecast and both continuations',seed,flush=True)
    ub=inputs(base,'blind')
    for i in (0,int(np.where(base['u']&base['take'])[0][0]),len(ub)-1):
        check_row(blind(ub[i]),i,u)
    print('U replay including S and endpoints')
    for action in ('predict','swap','timing','pressure','release'):
        d=load(ROOT/(action+'.npz'))
        tasks=design(base,z,action)
        np.testing.assert_array_equal(d['i'],[t[0] for t in tasks])
        which={0,len(tasks)-1}
        for k in (0,1,2):
            kk=np.flatnonzero(d['i'][:,2]==k)
            if len(kk): which.add(int(kk[0]))
        for i in sorted(which):
            check_row(getattr(forks,action)(tasks[i]),i,d)
        print(action,'exact rows',sorted(which),'of',len(tasks))
    for action in ('late','complement','unaligned'):
        path=ROOT/(action+'.npz')
        if path.exists():
            tasks=late.jobs(base,z,u,action)
            d=load(path)
            for i in {0,len(d['seed'])-1}:
                check_row(late.follow(tasks[i]),i,d)
            print(action,'first and last paired replay exact')
    if (ROOT/'bracket.npz').exists():
        jobs=brackets.tasks(base,z)
        for action,fn in [('bracketpred',brackets.forecast),('bracket',brackets.future)]:
            d=load(ROOT/(action+'.npz'))
            for i in sorted({0,len(d['i'])-1}):
                check_row(fn(jobs[i]),i,d)
            print(action,'first and last matched bracket replay exact')
    pred=finite.numeric()
    exact(pred,load(ROOT/'finitepred.npz'))
    y=load(ROOT/'finite.npz')
    x=finite.measure(pred,2217998,4096)
    exact(x,y)
    x=finite.measure({k:v[-6:] for k,v in pred.items()},2217997,32768)
    exact(x,load(ROOT/'fold.npz'))
    print('finite prediction, 57×4096 batches and 6×32768 batches exactly reproduced')

if __name__=='__main__': replay()
