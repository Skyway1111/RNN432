"""Scoring rules fixed independently of suffix outcomes. Paired intervals resample starts."""
import argparse

from experiment import ARMS, CUT, END, HERE, LABELS, PROBES, digest, np, sides
from coverage import fractions
from follow import LATE, LATER, MAJOR


class Boot:
    def __init__(self, n):
        self.n = n
        self.index = np.random.default_rng(1450000).integers(n,size=(10000,n),dtype=np.int32)
        self.count = np.stack([np.bincount(i,minlength=n) for i in self.index]).astype(float)
        self.rate = self.count/n

    @staticmethod
    def show(key, point, values):
        ci = np.nanpercentile(values,[2.5,97.5])
        count = np.isfinite(values).sum()
        print(f'{key:41} {point:10.5f}  [{ci[0]:10.5f}, {ci[1]:10.5f}]',
              '' if count==len(values) else f'valid {count}')
        return point,ci[0],ci[1]

    def mean(self, key, value):
        x = np.array(value,float)
        assert x.shape==(self.n,)
        return self.show(key,x.mean(),self.rate@x)

    def gap(self, key, x, test):
        test = np.asarray(test,bool)
        if not test.any() or test.all():
            print(key, "undefined, one stratum empty")
            return
        rate = self.count@test
        a = self.count@(test*x)
        b = self.count@((~test)*x)
        with np.errstate(divide='ignore',invalid='ignore'):
            return self.show(key,np.mean(x[test])-np.mean(x[~test]),a/rate-b/(self.n-rate))

    def ratio(self,key,num,den):
        with np.errstate(divide='ignore',invalid='ignore'):
            return self.show(key,np.sum(num)/np.sum(den),(self.count@num)/(self.count@den))


def release(grid):
    """First check of four consecutive bilateral checks, or end+1 if censored."""
    good = grid==0
    run = good[:,:-3]&good[:,1:-2]&good[:,2:-1]&good[:,3:]
    return np.where(run.any(1),CUT+128*(run.argmax(1)+1),END+1)


def signed(x):
    return [int((x==k).sum()) for k in (1,-1,0,2)]


def delta(x,i,j):
    return x[:,i].astype(float)-x[:,j].astype(float)


def tabulate(z, mask, names, tag, compact=False):
    n = len(names)
    grid, events = z['grid'][mask], z['events'][mask]
    y, twin = grid[:,-1], z['twin_side'][mask]
    W = events[:,:,0]
    print('\n',tag,'N',len(y),'W by 11264/12288/14080/16384, med W censored, input, >.01, sign, W before any mask or label split,',
          'strict +/−/both/tie, twin differs, differs vs N, hits at 16384, mean late bilateral, median first 4, tie mass, acc')
    start = release(grid)
    late = (grid[:,31:]==0).mean(1)
    quality = z['quality'][mask]
    for i in range(n):
        if compact and names[i] not in ('N','L','R','H','M','G','half','BL','BH','turn','bend'):
            continue
        w, e = W[:,i], events[:,i]
        before = (w<e[:,4:].min(1)).sum() if names[i] in ('N','L','R','H','turn','bend') else '-'
        print(f'{names[i]:>5}',*((w<=t).sum() for t in (11264,12288,14080,16384)),
              int(np.median(w)),*(e[:,1:4]<=END).sum(0),before,*signed(y[:,i]),
              (y[:,i]!=twin[:,i]).sum(),(y[:,i]!=y[:,0]).sum(),(y[:,i]==z['labels'][mask,0]).sum(),
              f'{late[:,i].mean():.4f}',int(np.median(start[:,i])),
              *(f'{v:.5f}' for v in quality[:,i].mean(0)))
    if compact:
        b = Boot(len(y))
        b.mean('H−L bilateral',delta(y==0,3,1))
        b.mean('R−L W through 14080',delta(W<=14080,2,1))
        b.mean('H,L support disagreement',y[:,3]!=y[:,1])
        if (y[:,3]==y[:,1]).all():
            print('No disagreements. Exact one-sided 95% binomial upper bound',1.-.05**(1./len(y)))


def primary(z):
    n = (z['stratum']==0).sum()
    b = Boot(n)
    events = z['events'][:n]
    W = events[:,:,0]
    grid = z['grid'][:n]
    y = grid[:,-1]
    pred = z['labels'][:n]
    start = release(grid)
    late = (grid[:,31:]==0).mean(1)
    early = W<=14080
    both = y==0
    N,L,R,H,F,M,G,J,C,A,plus,minus,norm,half,VL,BL,VH,BH,turn,bend = range(len(ARMS))
    print('\nP1  W by 14080, probability differences')
    for i,j in [(R,L),(N,L),(H,R),(J,L),(norm,L),(C,L),(A,L),(M,L),(G,M),(N,M),(N,R),
                (N,norm),(N,half),(N,turn),(N,bend),(F,R),(BL,L),(BH,H),(VH,VL),(BH,BL)]:
        b.mean(ARMS[i]+' minus '+ARMS[j],delta(early,i,j))
    b.mean('mean ± minus L',(delta(early,plus,L)+delta(early,minus,L))/2)
    for i in (N,L,R,H,turn,bend):
        keep = early[:,i]
        before = W[:,i]<events[:,i,4:].min(1)
        if keep.any():
            b.ratio(f'{ARMS[i]} before masks/labels among W',keep&before,keep)
        print('at or before W through warmup, gate / aux / label',
              ARMS[i],(events[:,i,4:]<=np.minimum(W[:,i,None],END)).sum(0))
    print('Perturbation effects and unperturbed openings')
    d = (z['twin_side'][:n]!=y)
    for i in (N,L,R,H,F,M,G,J,half,BL,BH,turn,bend):
        print(ARMS[i],'twin differs, W by warmup and no twin change, no W and twin change, W before first 4 of actual openers',
              d[:,i].sum(), ((W[:,i]<=END)&~d[:,i]).sum(),((W[:,i]>END)&d[:,i]).sum(),
              ((W[:,i]<start[:,i])&(start[:,i]<=END)).sum(),(start[:,i]<=END).sum())
    print('Restricted W delay in updates, truncated at 14080')
    for t in [11264,12288,END]:
        b.mean(f'H−R W through {t}',delta(W<=t,H,R))
    for i,j in [(L,R),(L,N),(R,H),(R,F),(half,N),(norm,N),(turn,N),(bend,N)]:
        b.mean(ARMS[i]+' minus '+ARMS[j],delta(np.minimum(W,14080),i,j))

    print('\nP2  Unperturbed 16384 bilateral fractional differences')
    for i,j in [(H,L),(H,R),(R,L),(N,L),(H,N),(N,M),(G,M),(L,M),(N,R),(R,G),(F,R),(J,L),
                (C,L),(A,L),(norm,L),(plus,L),(minus,L),(N,half),(half,L),(VL,L),(VH,H),
                (VH,VL),(BH,BL),(BH,H),(BL,L),(turn,N),(bend,N)]:
        b.mean(ARMS[i]+' minus '+ARMS[j],delta(both,i,j))
    b.mean('(H−L) minus (BH−BL)',delta(both,H,L)-delta(both,BH,BL))
    b.mean('(H−L) minus (VH−VL)',delta(both,H,L)-delta(both,VH,VL))
    print('Controls, bilateral time fractions (12288..16384) and first of 4 (censor 16385)')
    for i,j in [(H,L),(H,R),(R,L),(N,L),(F,R),(R,N),(M,N),(norm,L),(half,L),(VH,VL),
                (BH,BL),(turn,N),(bend,N)]:
        key = ARMS[i]+' minus '+ARMS[j]
        b.mean(key+' fraction',delta(late,i,j))
        b.mean(key+' first 4 time',delta(start,i,j))
    print('Counts at checkpoints')
    print('t',*ARMS)
    for t in (10240,11264,12288,12800,13312,14080,14336,14848,15360,15872,16384):
        print(t,*(grid[:,(t-CUT)//128-1]==0).sum(0))
    print('Off-diagonal support differences at 16384')
    for i,j in [(H,L),(H,R),(R,L),(N,L),(N,R),(F,R),(M,L),(N,half),(N,bend),(N,turn)]:
        print(ARMS[i],ARMS[j],'open only left/right, both, neither',
              *(((both[:,i]==u)&(both[:,j]==v)).sum() for u,v in [(1,0),(0,1),(1,1),(0,0)]))
    b.mean('H−L accuracy',delta(z['quality'][:n,:,1],H,L))
    b.mean('H−L tie mass',delta(z['quality'][:n,:,0],H,L))
    b.mean('H−L support discrepancy',y[:,H]!=y[:,L])

    print('\nP3a  Absolute W timing error through 16384, 16385 means no W')
    observed = W[:,[L,R,H]]
    target = z['time'][:n]
    error = abs(target-observed)
    naive = abs(12711-observed)
    fixed = abs(target[:,1:2]-observed)
    print('L R H mean absolute error and prior-rule MAE, median signed time residual forecast−actual')
    print(error.mean(0),naive.mean(0),fixed.mean(0),np.median(target-observed,0))
    b.mean('forecast MAE',error.mean(1))
    b.mean('constant minus forecast MAE',(naive-error).mean(1))
    b.mean('unscaled P minus forecast MAE',(fixed-error).mean(1))
    b.mean('H unscaled P minus forecast MAE',(fixed-error)[:,2])
    for i in [L,R,H]:
        hit = observed[:,i-1]<=END
        if hit.any():
            b.ratio(f'{ARMS[i]} conditional MAE',error[:,i-1]*hit,hit)

    print('Exploratory stronger clock control. Vary q only about the same 12711 step heuristic')
    q_only = np.clip(12711.*np.array([1./16.,1.,4.])**(-.2),CUT,END+1)
    simple = abs(q_only-observed)
    print('q only predictions, MAE',q_only,simple.mean(0))
    b.mean('q only minus fitted P pooled MAE',(simple-error).mean(1))
    b.mean('q only minus fitted P on R',simple[:,1]-error[:,1])
    b.mean('q only minus fitted P on H',simple[:,2]-error[:,2])
    print('\nP3b  Signed opening forecast at 8192')
    forecast = np.column_stack([pred, np.zeros(n),z['side'][:n]])
    keys = ['Z','3A','D+r','A','r','D','always both','keep']
    acc = forecast==y[:,0,None]
    print('N baseline',*signed(y[:,0]),'correct among',n,dict(zip(keys,acc.sum(0).tolist())))
    b.mean('Z native accuracy',acc[:,0])
    for i in range(1,len(keys)):
        b.mean('Z accuracy minus '+keys[i],delta(acc,0,i))
    near = abs(z['Z'][:n])<=.30
    print('near Z and away group sizes',near.sum(),(~near).sum())
    for i,j in [(H,L),(R,L),(N,R),(F,R),(N,L),(H,N),(N,bend)]:
        diff = y[:,i]!=y[:,j]
        key = ARMS[i]+','+ARMS[j]
        print(key,'different near and away', diff[near].sum(),diff[~near].sum())
        b.gap(key+' near minus away discrepancy',diff,near)
        b.gap(key+' near minus away net bilateral',delta(both,i,j),near)
    b.gap('native vs twin near minus away',y[:,0]!=z['twin_side'][:n,0],near)
    print('Z<−.30, near, Z>.30 counts bilateral W, signed support changes, correct')
    for subset in (z['Z'][:n]<-.30,near,z['Z'][:n]>.30):
        print('n',subset.sum())
        for i in (N,L,R,H,F,M,G,half,norm):
            print(ARMS[i],both[subset,i].sum(),early[subset,i].sum(),(y[subset,i]!=y[subset,N]).sum(),
                  (y[subset,i]==pred[subset,0]).sum())


def variance(z):
    if "local" in z:
        print("First-update max errors F+R−2L, H−L−sqrt(4.2)(R−L) in [w,m], and C adaptive projection",np.nanmax(z["local"][:,:5],0))
        print("First-update RMS R−L and H−L weight change",np.sqrt(np.mean(z["local"][:,5:]**2,axis=0)))
    if "location" in z:
        loc = z["location"]
        print("Same-sign active site control at 8192",len(loc),"max sample proportionality error",loc[:,-1].max())
        print("Percentiles 10,50,90. rho, predicted adaptive and gate dose ratios C over L, actual adaptive and gate on first step")
        print(np.percentile(loc[:,:5],[10,50,90],axis=0))
    q = fractions(z['coverage'])
    print('\nNative wedge coverage, independent population integration')
    print('t, median wedge raw second share, resampled share of total variance,',
          'raw shares |z|≤1 and ≤4, for gradient then fixed-mask derivative')
    for i,t in enumerate(np.r_[CUT,PROBES]):
        print(t,*[f'{x:.5f}' for x in np.median(q[:,i],0)])
    b = Boot(len(q))
    for col,title in [(1,'gradient'),(5,'fixed derivative')]:
        for i in (0,2,-1):
            data = q[:,i,col]
            t = np.r_[CUT,PROBES][i]
            b.mean(f'{title} resampled share {t}',data)
            print('percentiles 1,10,90,99',np.percentile(data,[1,10,90,99]))
    x = z['stats'][:len(q)]
    print('Realized K/site diagnostics, unperturbed arms at own weights, late window 12288..16384')
    print('arm, RMS native gradient, RMS outside, RMS candidate m gradient, RMS replacement, sqrt(mean v),',
          'mean abs native site step incl decay, mean count')
    for j,name in enumerate(ARMS):
        if name in ('turn','bend','half'):
            continue
        v = x[:,4:,j].mean(0).sum(0)/4096
        row = [f'{q:.6g}' for q in np.r_[np.sqrt(v[[0,2,3,4,5]]),v[8],v[10]]]
        if name in ('M','G'):
            row[1] = '-'
        print(name,*row)
    print('For N, norm, ± and second-only arms the candidate is hypothetical. Outside means g−wedge.')
    print('M,G use the full gradient. Their wedge sums were not computed.')
    site = x[:,:,ARMS.index('J'),4]
    print('J starts with nonzero correction per window and overall',(site>0).sum(0),(site.sum(1)>0).sum())
    count = x[:,4:,0,10].sum()/len(x)/4096
    print('Native near observations per batch late',count,'additional conditional observations',16*count)


def restoration(z,follow):
    n = len(follow['seed'])
    assert np.array_equal(follow['seed'],z['seed'][:n])
    start = z['grid'][:n,-1]
    state = np.concatenate([start[:,None],follow['support']],axis=1)
    print('\nStock restoration unperturbed arms, 128-grid training edits stop at 16384')
    print('time, bilateral counts',*ARMS)
    for t,y in zip([END]+LATE,state.transpose(1,0,2)):
        print(t,*(y==0).sum(0))
    def transitions(w, times, names):
        print('Pair, time, n, discrepant, originally different with both exact outcomes preserved,',
              'originally different now both bilateral, new disagreements')
        for a,c in [('H','L'),('R','L'),('N','L'),('N','R'),('H','N'),('N','M'),('N','G'),
                    ('N','norm'),('N','half'),('BH','BL'),('N','turn'),('N','bend')]:
            i,j = names.index(a),names.index(c)
            first = w[:,0,i]!=w[:,0,j]
            for t,y in zip(times,w.transpose(1,0,2)):
                keep = (y[:,i]==w[:,0,i])&(y[:,j]==w[:,0,j])
                now = y[:,i]!=y[:,j]
                print(a,c,t,len(y),now.sum(),(first&keep).sum(),(first&(y[:,i]==0)&(y[:,j]==0)).sum(),
                      (~first&now).sum())
    transitions(state,[END]+LATE,ARMS)
    def effect(w, times, names, quality):
        boot = Boot(len(w))
        i,j = names.index('H'),names.index('L')
        initial = delta(w[:,0]==0,i,j)
        for t,y in zip(times,w.transpose(1,0,2)):
            boot.mean(f'{t} H−L bilateral',delta(y==0,i,j))
            boot.mean(f'{t} H,L disagreement',y[:,i]!=y[:,j])
        boot.mean('reduction in net H−L vs warmup',initial-delta(w[:,-1]==0,i,j))
        print('Exploratory reversal relative to stock N and exact terminal quality')
        for a in (0,i,j):
            print(names[a],'new bilateral / lost by terminal',
                  ((w[:,0,a]!=0)&(w[:,-1,a]==0)).sum(),((w[:,0,a]==0)&(w[:,-1,a]!=0)).sum())
        for a,c in [(i,0),(i,j)]:
            closed = (w[:,0,a]!=0)&(w[:,0,c]!=0)
            print('Postselected both closed at warmup',names[a],names[c],closed.sum(),
                  'at horizon open only left / only right / both / neither',
                  *(((w[closed,-1,a]==0)==l).astype(int)@((w[closed,-1,c]==0)==r).astype(int)
                    for l,r in [(1,0),(0,1),(1,1),(0,0)]))
        print('Tie mass and first-index accuracy by arm',names)
        print(quality.mean(0).T)
        for key in ('L','R','H','M','G','F','C','A','half','BL','BH','turn','bend'):
            if key not in names:
                continue
            a = names.index(key)
            warm = delta(w[:,0]==0,a,0)
            late = delta(w[:,-1]==0,a,0)
            boot.mean(f'{times[-1]} {key}−N bilateral',late)
            boot.mean(f'{key}−N change since warmup',late-warm)
            boot.mean(f'{times[-1]} {key}−N accuracy',delta(quality[:,:,1],a,0))
            print(key,'newly both, lost both since 16384',((w[:,0,a]!=0)&(w[:,-1,a]==0)).sum(),
                  ((w[:,0,a]==0)&(w[:,-1,a]!=0)).sum())
        for left,right in [('A','H'),('half','L'),('F','R'),('H','R'),('BH','BL'),('VH','VL')]:
            if left not in names or right not in names:
                continue
            ix,jx = names.index(left),names.index(right)
            key = left+'−'+right
            boot.mean(key+' 16384 both',delta(w[:,0]==0,ix,jx))
            boot.mean(f'{key} {times[-1]} both',delta(w[:,-1]==0,ix,jx))
            boot.mean(f'{key} {times[-1]} accuracy',delta(quality[:,:,1],ix,jx))
        boot.mean(f'{times[-1]} H−L accuracy',delta(quality[:,:,1],i,j))
        boot.mean(f'{times[-1]} H−L tie mass',delta(quality[:,:,0],i,j))
        active = initial!=0
        if active.any():
            boot.ratio('of initial H,L switches still different',
                       active&(w[:,-1,i]!=w[:,-1,j]),active)
    effect(state,[END]+LATE,ARMS,follow["quality"])
    if 'more' in follow:
        nn = len(follow['more'])
        print('Longer horizon fixed initial subset',nn,*MAJOR)
        ix = [ARMS.index(key) for key in MAJOR]
        series = np.concatenate([state[:nn,[0,-1]][:,:,ix],follow['later']],axis=1)
        times = [END,LATE[-1]]+LATER
        for t,y in zip(times,series.transpose(1,0,2)):
            print(t,*(y==0).sum(0))
        transitions(series,times,MAJOR)
        effect(series,times,MAJOR,follow["late_quality"])


def repeat(z, second):
    n = len(second['seed'])
    assert np.array_equal(z['seed'][:n],second['seed'])
    tag = 'Independent PCG64 future suffix on first sensitive starts'
    names = second['names'].tolist()
    tabulate(second,slice(None),names,tag)
    ix = [ARMS.index(name) for name in names]
    u = z['grid'][:n,-1][:,ix]
    y = second['grid'][:,-1]
    b = Boot(n)
    print('Native differences across suffixes, and paired effect on replication')
    mask = abs(z['Z'][:n])<=.30
    print('Near vs away H,L replication counts',(y[mask,3]!=y[mask,1]).sum(),mask.sum(),
          (y[~mask,3]!=y[~mask,1]).sum(),(~mask).sum())
    b.mean('native fresh disagreement',u[:,0]!=y[:,0])
    b.mean('Z signed hit',y[:,0]==z['labels'][:n,0])
    b.mean('Z signed hit minus always both',delta(np.column_stack([y[:,0]==z['labels'][:n,0],
                                                              y[:,0]==0]),0,1))
    for a,c in [('H','L'),('N','L'),('R','L'),('H','R'),('F','R'),('bend','N'),('turn','N'),('VH','VL'),('BH','BL'),('N','R'),('half','L')]:
        if a not in names or c not in names:
            continue
        i,j = names.index(a),names.index(c)
        b.mean(a+'−'+c+' W by 14080',delta(second['events'][:,:,0]<=14080,i,j))
        b.mean(a+'−'+c+' bilateral',delta(y==0,i,j))
        b.mean(a+'−'+c+' difference to original',delta(y==0,i,j)-delta(u==0,i,j))
    b.gap('H,L discrepancy near minus away',y[:,3]!=y[:,1],abs(z['Z'][:n])<=.3)


def verify(z):
    w = z['endstate'][:,:,0]
    s = sides(w)
    np.testing.assert_array_equal(s,z['grid'][:,-1])
    np.testing.assert_array_equal(w,z['probe'][:,-1])
    np.testing.assert_array_equal(z['grid'][:,(PROBES-CUT)//128-1],sides(z['probe']))
    np.testing.assert_array_equal(z['twin_side'],sides(z['twin']))
    assert np.isfinite(z['endstate']).all() and np.isfinite(z['quality']).all()
    assert z['error'].max()<1e-10
    print('Native and twin endpoint dyadics',s.size*2,'probe checks',z['probe'].size//10,
          'norm max, unmatched',z['error'].max(0),'exact perturbations',(z['dose']==2.**-48).sum(),
          'zero',(z['dose']==0).sum(),'dose min,max',z['dose'].min(),z['dose'].max())


def report(dest):
    z = dict(np.load(dest/'evidence.npz'))
    print('self-noise. Recount from saved arrays, exact dyadic labels, paired starts.')
    print('W = first maximum absolute weight gap >1e−9 for +2^−48 weak input at 8192.')
    print('All W times without hit are 16385. Mask and label scans N,L,R,H,turn,bend through W only.')
    print('Intervals pointwise paired 95% percentile, 10000 bootstrap draws of starts PCG64 1450000.')
    print('No multiplicity adjustment. Initial selection uses different 24-block forecasts. Seed strata overlap for ordinary.')
    print('support convention +1 class 0 only, −1 class 1 only, 0 both, 2 all tie. Accuracy gives ties to class 0.')
    verify(z)
    print('Frozen forecasts SHA256',digest(*(z[k] for k in ['seed','state','rng','group','k','side',
                                                 'A','D','C','P','r','Z','labels','time','stratum'])))
    for i,name in enumerate(LABELS):
        mask = z['stratum']==i
        print('8192 signed support',name,signed(z['side'][mask]))
        tabulate(z,mask,ARMS,name,compact=i>0)
    primary(z)
    variance(z)
    if (dest/'alternate.npz').exists():
        alt = dict(np.load(dest/'alternate.npz'))
        verify(alt)
        repeat(z,alt)
    if (dest/'restored.npz').exists():
        follow = dict(np.load(dest/'restored.npz'))
        np.testing.assert_array_equal(follow['support'],sides(follow['end']))
        if 'more' in follow:
            np.testing.assert_array_equal(follow['later'],sides(follow['more']))
        restoration(z,follow)
    if (dest/'positive.npz').exists():
        import positive
        positive.report(dest)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dest',type=type(HERE),nargs='?',default=HERE)
    report(parser.parse_args().dest)
