"""Paired inference. Training seeds are the independent units."""
import numpy as np

from spec import ARMS, BOOT, HERE, PILOT, SPLIT, STOP, SWITCH, TEST, TIMES


def fmt(x):
    return ' '.join(f'{v:.6f}' for v in x)


def report():
    with np.load(HERE / 'scores.npz') as z:
        seeds, fields = z['seeds'], z['fields'].tolist()
        main, repeat = z['scores']
        cross = z['cross'] if 'cross' in z else None
        steps = z['steps'] if cross is not None else None
        hard = z['hard'] if 'hard' in z else None
        hard_steps = z['hard_steps'] if hard is not None else None
        assert list(z['arms']) == list(ARMS) and np.array_equal(z['times'], TIMES)
    n = len(seeds)
    rng = np.random.default_rng(BOOT)
    idx = rng.integers(0,n,size=(20000,n))
    counts = np.bincount((idx + n*np.arange(len(idx))[:,None]).ravel(),minlength=idx.size).reshape(-1,n)/n

    def stats(v):
        assert v.shape == (n,) and np.isfinite(v).all()
        lo, hi = np.quantile(counts @ v,[.025,.975])
        return v.mean(),lo,hi

    def line(label,v,threshold=None,op='>',lower=False):
        m,l,h = stats(v)
        status = ''
        if threshold is not None:
            test = l if lower else m
            passed = {'>':test>threshold, '>=':test>=threshold, '<=':test<=threshold,
                      '|.|<':abs(test)<threshold}[op]
            status = f" {'PASS' if passed else 'MISS'} {'lo' if lower else 'mean'}{op}{threshold}"
        print(f'{label:30s} {m: .6f} [{l: .6f},{h: .6f}] positive={sum(v>0)}/{n}{status}')

    def at(a,k='R10',t=SWITCH,data=main):
        pos = np.searchsorted(TIMES,t)
        assert TIMES[pos]==t
        return data[:,ARMS.index(a),pos,fields.index(k)]

    def diff(ab,k='R10',t=SWITCH,data=main):
        return at(ab[0],k,t,data)-at(ab[1],k,t,data)

    print('reversal-teaching d4079411d246c87c | f8c1ec11f4931f59763e7967cc2545ec6df5f40d')
    print('ARC alg-zoo 4433f505a90e85a37d35d34f80f6cccf4a37cef4 | M16,10 432 bias-free ReLU RNN')
    print(f'{n} independent paired CPU-init / CUDA Gaussian seeds {seeds[0]}..{seeds[-1]}. Pilots {PILOT},{PILOT+1} excluded by design.')
    print('FP32 native nn.RNN, B1024, fused AdamW wd=.001 defaults, no clipping, ARC full 2^20-update schedule prefix.')
    print('LR(t)=.01 min(t/16384,1) max(.01^(2t/2^20),.01), t starts at 0. t0=65536, end=131072.')
    print('N natural. T projects position 10, C projects 9. At t0 T and C resume N, K continues T from same weights, Adam state and batches.')
    print('Other 9 maximum M, runner-up S. H=Phi(-M), L=Phi(S). Above M or below S target H/(H+L) on M and L/(H+L) on S. Else keep the true label.')
    print('Rj = strict all-class wins in all four orientations x high/low, varying position j (1-based), weighted min(H,L).')
    print('Pair considers the two competing old classes only. H,L and alternate choices use branch masses. Middle and acc use iid samples.')
    print('G=E[I_i]/E[|Wi_i| |Wo_ai-Wo_bi| (xH-xL)], i maximizes |Wi_i|sd(Wo_old,i), E weighted min(H,L).')
    print('Rcut removes i’s orientation x branch term, Rsham removes same magnitude orientation term with +/- signs averaged. Rextra=Rsham-Rcut.')
    print('gain=E|I_i|/E[bound], align=E[I_i]/E|I_i|, gap=E[I]/E[sum absolute pair margins].')
    print(f'Common FP64 PCG64 quartets seed {TEST}: 65536 at t0, 16384 elsewhere. Ordinary iid 65536 seed {TEST+1}. Repeat +2.')
    print(f'Paired percentile 95% intervals resample {n} seeds 20000 times PCG64 {BOOT}, conditional on fixed inputs. No multiplicity adjustment.')
    print('\nRegistered primary at t0, both lower limits required')
    line('R10 N-T',diff('NT'),.10,lower=True)
    line('R10 C-T',diff('CT'),.08,lower=True)
    print('\nRegistered secondary at t0')
    line('R9 T-C',diff('TC','R9'),.08)
    for a in 'NC':
        line('H '+a+'-T',diff(a+'T','H'),.25)
    line('old second on H T-N',diff('TN','old2H'),.20)
    for k in ['L','middle']:
        line(k+' N-T',diff('NT',k),.08,'|.|<')
    for a in 'NC':
        line('G '+a+'-T',diff(a+'T','G'),.02)
    line('Rextra N',at('N','Rextra'),.02)
    print('\nRegistered timing. First of two consecutive grid points through t0. Median among observed.')
    grid = np.arange(4096,SWITCH+1,4096)
    for a,threshold,op in [('N',.7,'>='),('C',.6,'>='),('T',.2,'<=')]:
        series = main[:,ARMS.index(a),np.searchsorted(TIMES,grid),0]
        passes = series>=.1
        adjacent = passes[:,:-1] & passes[:,1:]
        ok = adjacent.any(1)
        t = grid[adjacent.argmax(1)[ok]]
        line(f'{a} observed={len(t)} median={np.median(t) if len(t) else "-"}',ok,threshold,op)
        print(' first times counts',list(zip(*[z.tolist() for z in np.unique(t,return_counts=True)])),'censored',n-len(t))
    print('\nRegistered recovery R10')
    line('N-T +256',diff('NT',t=SWITCH+256),.10)
    line('T-K +4096',diff('TK',t=SWITCH+4096),.05)
    regain = diff('TK',t=STOP)
    gap = diff('NK',t=STOP)
    line('T-K end',regain)
    line('N-K end',gap)
    line('(T-K) - 2/3(N-K) end',regain-(2/3)*gap,0.,'>=')
    ratio = (counts@regain)/(counts@gap)
    print(' ratio of means, lo hi',fmt([regain.mean()/gap.mean(),*np.quantile(ratio,[.025,.975])]))
    line('N-T end',diff('NT',t=STOP),.08,'|.|<')

    print('\nTeacher selectivity, descriptive paired contrasts at t0')
    line('(C-T) R10 minus R9',diff('CT')-diff('CT','R9'))
    for k in 'pair acc iidH iidL Rextra G gain align I Ii gap'.split():
        for ab in ('NT','CT'):
            line(f'{k} {ab[0]}-{ab[1]}',diff(ab,k))
    print('\nArm means, t0 (K duplicates T), +256, +4096, end')
    for t in [SWITCH,SWITCH+256,SWITCH+4096,STOP]:
        columns = [k for k in fields if k!='receiver']
        print('step arm',' '.join(columns))
        for a in ARMS:
            print(t,a,fmt([at(a,k,t).mean() for k in columns]))
    print('\nTrajectory')
    print('updates arm R10 pair H L old2H G positiveI I gain align gap')
    for j,t in enumerate(TIMES):
        for a in (ARMS if j>SPLIT else ARMS[:3]):
            print(t,a,fmt([at(a,k,t).mean() for k in 'R10 pair H L old2H G positiveI I gain align gap'.split()]))
    print('\nRepeat on independent inputs with same weights')
    for t in (SWITCH,SWITCH+4096,STOP):
        for ab in ('NT','CT') if t==SWITCH else ('NT','TK'):
            for k in ('R10','R9','H','L','middle','old2H','G'):
                line(f'{t} {k} {ab[0]}-{ab[1]}',diff(ab,k,t,repeat))
        line(f'{t} N Rextra',at('N','Rextra',t,repeat))
    for cutoff in (.05,.10,.15,.20):
        print('timing sensitivity cutoff',cutoff,'N,T,C observed counts among',n)
        s = main[:,:3,np.searchsorted(TIMES,grid),0] >= cutoff
        print('first',s.any(-1).sum(0),'adjacent',(s[:,:,1:]&s[:,:,:-1]).any(-1).sum(0),
              'through t0, last two',(s[:,:,-2:].all(-1)).sum(0))

    if cross is not None:
        print('\nExploratory crossover. Same pre-switch weights, Adam, schedule and batches within each origin.')
        print('origin destination updates R10 R9 pair H L old2H G acc middle')
        keys = [fields.index(k) for k in 'R10 R9 pair H L old2H G acc middle'.split()]
        for a,name in enumerate(ARMS[:3]):
            for b,dest in enumerate(ARMS[:3]):
                means = cross[:,a,b].mean(0)
                for step,row in zip(steps,means):
                    print(name,dest,step,fmt(row[keys]))
            for step in (256,4096,steps[-1]):
                idx = np.searchsorted(steps,step)
                for k in ('R10','R9','H','L','G','middle','acc'):
                    v = cross[:,a,:,idx,fields.index(k)]
                    line(f'{name} +{step} {k} C-T',v[:,2]-v[:,1])
                v = cross[:,a,:,idx,0]
                line(f'{name} +{step} R10 N-C',v[:,0]-v[:,2])
    if hard is not None:
        print('\nExploratory one-hot sampling from the projected targets. Independent CUDA generator seed+1000000.')
        print('Same starting N or T checkpoint, shuffled target draws shared between T,C. hard axes seed,origin N/T,destination T/C,step,field.')
        for a,name in enumerate('NT'):
            for j,t in enumerate(hard_steps):
                idx = np.searchsorted(steps,t)
                for k in ('R10','R9','H','L','G','middle','acc'):
                    f = fields.index(k)
                    v = hard[:,a,:,j,f]
                    contrast = v[:,1]-v[:,0]
                    line(f'{name} +{t} {k} hard C-T',contrast)
                    soft = cross[:,a,2,idx,f]-cross[:,a,1,idx,f]
                    line(f'{name} +{t} {k} hard-soft C-T',contrast-soft)
    print('\nSeed-level R10 t0(N,T,C), R9 t0(N,T,C), R10 +4096(N,T,C,K), end(N,T,C,K)')
    cols = [at(a,k) for k in ('R10','R9') for a in 'NTC']+[at(a,t=t) for t in (SWITCH+4096,STOP) for a in ARMS]
    for seed,row in zip(seeds,np.column_stack(cols)):
        print(seed,fmt(row))
    print('\nFP64 scores.npz axes scores=(main/repeat,seed,arm,time,field), cross=(seed,origin,destination,step,field).')
    print('NaN = unscheduled. Receiver zero-based. weights.npz FP32 flattened Wi,Wh,Wo. pre=N,T,C grid 4096..65536.')
    print('post=N,T,C,K at +256,4096,8192,16384,65536. Extra at last crossover time in extra_arms order.')


if __name__ == '__main__':
    report()
