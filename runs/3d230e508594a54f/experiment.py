"""Initialize, forecast and seal the prospective trials."""
import sys

from pulse import *

SIZE = 24.
SHIFT = [512,2048,8192]
CORE = ['both']
MODES = ['both','v','m','square','length','layer','late','common']+[f'move{t}' for t in SHIFT]
DOSES = [.005,1.,6.,12.]
MODES += ['both']*len(DOSES)
SCALES = [SIZE]*(len(MODES)-len(DOSES))+DOSES
EVAL = TIMES[(TIMES>=64)&(TIMES<=WARM)]
SLOT = EVAL//64-1


def primary(n, offset=0):
    return metadata(1958000+offset,1958000+offset+n)


def forecast_set(z,block=4):
    start,noise = initial(z,SIZE)
    full = np.concatenate([noise,np.zeros_like(noise[:,:1])],axis=1)
    path,cross = integrate(start,full,WARM,block)
    signs = supports(path[:,:4])
    snaps = np.take(path,SLOT,axis=2).swapaxes(1,2)
    native = supports(snaps[:,:,-1])
    mark = (signs[:,:,-1]==0)@CONTRAST
    plain,times = integrate(start,noise,4096,1,-1)
    return dict(**z,grid=signs.transpose(0,2,1),pred=snaps,cross=cross,
                native=native,delta=mark,race=signed_inputs(plain[:,:,-1]),raceTime=times)


def move_set(z,block=4):
    out = []
    for at in SHIFT:
        path,_ = integrate(*initial(z,SIZE),WARM,block,at)
        out.append(path[:,:,-1])
    return dict(seed=z['seed'], move=np.stack(out,1))


def onset(grid, target):
    """First effect and last persistent arrival. Warm failures are right-censored."""
    t = (grid==0)@CONTRAST
    any_effect = t!=0
    first = np.where(any_effect.any(1), np.argmax(any_effect,axis=1)+1,t.shape[1]+1)
    wrong = np.sign(t)!=np.sign(target[:,None])
    stable = 1+np.where(wrong, np.arange(t.shape[1])[None]+1,0).max(1)
    return 64*np.column_stack([first,stable])


def controls(pred, nmark, nplain):
    m = pred['delta']!=0
    marked, flat = np.flatnonzero(m),np.flatnonzero(~m)
    return take(pred,np.r_[marked[:nmark],flat[:nplain]])


def forecast_batches(z,name,fn):
    radius()
    field()
    jobs = [take(z,slice(i,i+8)) for i in range(0,len(z['seed']),8)]
    results = []
    tick = time.process_time()
    for result in paired(fn,jobs):
        results.append(result)
        if len(results)%16==0:
            print('forecast',len(results)*8,round(time.process_time()-tick,2),flush=True)
    packed = {k:np.concatenate([part[k] for part in results]) for k in results[0]}
    np.testing.assert_array_equal(packed['seed'],z['seed'])
    save(name,packed)
    return packed


def dev(n):
    z = metadata(1959800,1960000)
    ix = np.r_[np.flatnonzero(z['conflict']),np.flatnonzero(~z['conflict'])][:n]
    z = take(z,ix)
    raw = load(TMP/'dev')
    truth = supports(raw['snaps'][:n,-1,4:8])
    actual = (truth==0)@CONTRAST
    for block in (8,4):
        tick = time.process_time()
        f = forecast_set(z,block)
        print('forecast seconds per start', (time.process_time()-tick)/n)
        for t in (2048,4096,8192,12288,14336,16384):
            signs = f['grid'][:,t//64-1]
            pred = (signs==0)@CONTRAST
            sel = pred!=0
            print('block',block,t,'n',sel.sum(),'signed predictions, mean actual, accuracy, signed effect and MSE',
                  np.round([pred.mean(),actual.mean(),(signs==truth).mean(),
                            np.sign(pred)@actual/max(1,sel.sum()),np.mean((pred-actual)**2)],4))
    ntest = min(3,n)
    ix = np.flatnonzero(f['delta']!=0)[:ntest]
    if not len(ix):
        ix = np.arange(min(n,2))
    sel = take(z,ix)
    tick = time.process_time()
    moves = move_set(sel)
    print('move CPU per', (time.process_time()-tick)/len(ix))
    tiny._kernel()
    match()
    tick = time.process_time()
    test = stack(list(paired(lambda i:trial(take(z,i),MODES,SCALES,dense=True),ix)))
    print('controls length error, CPU per', test['norm_error'].max(),(time.process_time()-tick)/len(ix))
    np.testing.assert_array_equal(raw['snaps'][ix,:,4:8],test['snaps'][:,:,:4])
    m = np.array([MODES.index('move'+str(t)) for t in SHIFT])
    y = supports(test['snaps'][:,-1,:-1]).reshape(len(ix),-1,4)
    print('move agreement', (y[:,m]==supports(moves['move'])).mean((0,2)))
    for a in range(len(ix)):
        for u,at in zip(m,SHIFT):
            sel = TIMES[TIMES<=WARM]<=at
            np.testing.assert_array_equal(test['snaps'][a,sel,:4],test['snaps'][a,sel,4*u:4*u+4])
    print('prior support trial and pre-reroute weights all exact')
    print('signed effect by mode',MODES,np.sign(f['delta'][ix])@(y==0).astype(float).transpose(1,0,2)@CONTRAST/len(ix))
    tick = time.process_time()
    first = trial(take(z,ix[0]),CORE,[SIZE],dense=True)
    print('core CPU per',time.process_time()-tick)
    np.testing.assert_array_equal(test['grid'][0],first['grid'])
    print('dev grid first, stable',onset(test['grid'],f['delta'][ix]),onset(f['grid'][ix],f['delta'][ix]))


def main(args):
    job = args[0]
    sizes = list(map(int,args[1:]))
    if job=='dev':
        dev(*sizes)
    elif job=='forecast':
        f = forecast_batches(primary(*sizes),'forecast',forecast_set)
        print('sign count',np.unique(f['delta'],return_counts=True))
    elif job=='main':
        z = take(load('forecast'),slice(sizes[0]))
        sample(z,CORE,[SIZE],'pulse',dense=True)
    elif job in ('move','controls'):
        z = controls(load('forecast'),*sizes)
        if job=='move':
            forecast_batches(z,'move',move_set)
        else:
            sample(z,MODES,SCALES,'controls')
    elif job=='alt':
        z = take(load('forecast'),slice(sizes[0]))
        sample(z,CORE,[SIZE],'alternate',limit=END,stage=42,dense=True)
    else:
        raise ValueError(job)


if __name__=='__main__':
    main(sys.argv[1:])
