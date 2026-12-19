"""Descriptive analyses, with the registered paired-start uncertainty convention."""
from bundle import *
from wheel import coherent


def line(name,*x):
    # One or more columns of paired differences, or (numerator, denominator) ratios.
    n = len(x[0][0] if isinstance(x[0],tuple) else x[0])
    a,b = [np.column_stack(c) for c in zip(*[(p if isinstance(p,tuple) else (p,np.ones(n))) for p in x])]
    m = boot_weights(n)
    assert a.shape==b.shape and np.isfinite(a).all() and np.all(b.sum(0)>0),name
    av = a.sum(0)/b.sum(0)
    v = (m@a)/(m@b)
    lo,hi = np.quantile(v,[.025,.975],axis=0)
    print(name,*[f'{p:.5f}[{q:.5f},{r:.5f}]' for p,q,r in zip(av,lo,hi)])


def history(cut,mid,late,e):
    print('Trajectory. J(S), J(Y), J(M), J(O), J(Q) first 128, share retaining cut S peak, share hitting target S peak')
    print('P uses unpermuted harmonic labels as a negative control. N has no J.')
    for a in 'EWPRGOI':
        ids = ix(a)
        n = len(ids)
        donor = ix('E')[::4//n] if a in 'RGOI' else ids
        at_cut = peak(cut['spec'][:,donor,-1,0])
        for data,key,ages in ((cut,'time_cut',FIRST),(mid,'time_a',EARLY),(late,'time_b',LATE)):
            if data is cut and a in 'RGOI':
                continue
            for k,t in enumerate(ages):
                q = data['spec'][:,ids,k]
                now = peak(q[:,:,0])
                hit = now[:,np.arange(n),[0]*(n//2)+[3]*(n//2)].mean(1)
                retention = (at_cut*now).sum(2).mean(1)
                u = jstat(e[key][:,ids,k,:5])
                c = jstat(q)[:,:4].mean(0)
                print(a,t,*np.round(np.r_[c,u.mean(),retention.mean(),hit.mean()],5))
                if a in 'EWR':
                    line('  Q first 128',u)
                    line('  retain all',retention)
    print('Untreated and paired native accuracy all ages. N absolute, others minus N')
    for v,ages,arms in ((cut,FIRST,'NEWP'),(mid,EARLY,FULL),(late,LATE,FULL)):
        for k,t in enumerate(ages):
            x = v['task'][:,:,k,0]
            line(str(t),x[:,0],*[x[:,ix(a)].mean(1)-x[:,0] for a in arms[1:]])
    print('Early dose. R path low minus high, R gradient path difference, R cross and shift distances')
    for a in 'EWP':
        p = e['movement_'+a+'path']
        h = (p[:,:2]-p[:,2:]).mean(1)
        line(a,h[:,1],h[:,3],*e['movement_'+a+'distance'][:,1].T)
    line('G cross vs shift',*e['movement_Gdistance'].T)


def destination(late,repeat,q,e):
    y = late['task'][:,:,-1]
    s = late['spec'][:,:,-1]
    a_q = q['power'][:,:,0]
    b_q = e['ct_spectra'][:,len(KEYS):,2]
    print('Terminal accuracy, high suffix accuracy, both old accuracy, choose maximum, six-correct, max mistaken under LL, prior runner mistaken under high')
    for a in FULL:
        idx = ix(a)
        r = q['leaders'][:,idx].mean((1,3))
        line(a,*y[:,idx,:4].mean(1).T,r[:,0],r[:,3],r[:,4])
        print('  Nmodels, min/median/max accuracy, ties per sequence, active gates',
              y[:,idx,0].size,np.quantile(y[:,idx,0],[0,.5,1]).round(6),y[:,idx,4:].mean((0,1)).round(7))
    print('Accuracy difference, old target with recent maximum, both old, six-correct')
    for a,b in [('E','P'),('E','N'),('W','N'),('R','N')]:
        z = y[:,ix(a),:3].mean(1)-y[:,ix(b),:3].mean(1)
        six = q['leaders'][:,:,0].mean(-1)
        line(a+' minus '+b,*z.T,six[:,ix(a)].mean(1)-six[:,ix(b)].mean(1))
    print('Directed effects A. J(S), J(M), J(O), J(Q), J(clip), J(Q on clean errors), J(wrong), signed loss six')
    lead = q['leaders']@BASIS.T/28
    for a in FULL[1:]:
        line(a,j(s[:,:,0],a),j(s[:,:,2],a),j(s[:,:,3],a),j(a_q,a),
             j(q['power'][:,:,1],a),j(q['power'][:,:,4],a),j(late['freq'][:,:,-1],a),-j(lead[:,:,0],a))
    print('B independent future batches. J(S), J(M), J(O), J(Q), J(wrong), A minus B J(Q), A/B positive J(Q) rate')
    for a in REPEAT[1:]:
        qa,qb = j(a_q,a),j(b_q,a)
        z = repeat['spec']
        line(a,j(z[:,:,0],a),j(z[:,:,2],a),j(z[:,:,3],a),qb,j(repeat['freq'],a),qa-qb,qa>0,qb>0)
    print('A matching exactly the two available head/input donors. J(R0-R2), R minus head, R minus input, R minus G')
    two = jstat(a_q[:,ix('R')[::2]])
    line('Q',two,two-j(a_q,'O'),two-j(a_q,'I'),j(a_q,'R')-j(a_q,'G'))
    print('Joint leader test. Low-high success, J(ll), J(high), J(llOther), J(highOther), -J(six near), -J(six far)')
    for a in FULL[1:]:
        v = j(lead,a)
        g = q['leaders'][:,ix(a),0].mean(-1)
        h = g.shape[1]//2
        line(a,(g[:,:h]-g[:,h:]).mean(1),*v[:,1:5].T,-v[:,11],-v[:,12])
    print('D. Answers cross, shift, excess, wrong cross, wrong shift, excess, same-stream cross different-choice rate')
    for a,d in zip(REPEAT[1:],e['interaction'].transpose(1,0,2,3)):
        line(a,d[:,0,0],d[:,0,1],d[:,0,0]-d[:,0,1],d[:,1,0],d[:,1,1],d[:,1,0]-d[:,1,1],d[:,2,0])
    print('Cross vs shift D(S), D(M), D(O), D(Q) and excess D(Q)')
    for a,d in zip(REPEAT[1:],e['interaction'].transpose(1,0,2,3)):
        p = quartet(a_q[:,ix(a)],b_q[:,ix(a)])
        line(a,*d[:,[3,5,6]].reshape(len(p),-1).T,*p.T,p[:,0]-p[:,1])
    print('A accuracy low minus high, low minus N, high minus N, signed excess M over S angular turn')
    for a in FULL[1:]:
        w = y[:,ix(a),0]
        left,right = w.reshape(len(y),2,-1).mean(2).T
        ang = late['ang'][:,ix(a),-1]
        d = (ang[:,:,2]-ang[:,:,0]).reshape(len(y),2,-1).mean(2)
        line(a,left-right,left-y[:,0,0],right-y[:,0,0],d[:,1]-d[:,0])
def calibration(x,y):
    # Observed/predicted regression slope across starts, with a free intercept.
    n = len(x)
    m = boot_weights(n)
    w = m@np.column_stack([x,y,x*y,x*x])
    def beta(a,b,c,d):
        return (c-a*b)/(d-a*a)
    lo,hi = np.quantile(beta(*w.T),[.025,.975])
    return f'{beta(x.mean(),y.mean(),(x*y).mean(),(x*x).mean()):.4f}[{lo:.4f},{hi:.4f}]'


def forecasts_report(late,q,e,pred,risk):
    s = late['spec'][:,:,-1]
    obs = np.stack([s[:,:,0],s[:,:,3],q['power'][:,:,0],s[:,:,2]],2)
    err = {k:np.square(z-obs).mean(3) for k,z in pred.items()}
    base = err['mean']
    ours = err['winner']
    print('Predicting the full power distribution. Absolute MSE of mean then winner across S O Q M')
    line('mean',*base.mean(1).T)
    line('winner',*ours.mean(1).T)
    print('Relative error vs mean across S O Q M all / Q on N / Q excess vs winner normalized by mean MSE')
    for k,v in err.items():
        line(k,*[(a,b) for a,b in zip(v.mean(1).T,base.mean(1).T)],
             (v[:,0,2],base[:,0,2]),((v-ours)[:,:,2].mean(1),base[:,:,2].mean(1)))
    print('MSE ratio Q vs mean by condition, early-copy and winner; Q peak correct fraction winner and mean')
    for a in FULL:
        def avg(x):
            return x[:,ix(a),2].mean(1)
        def hit(u):
            p = peak(obs[:,ix(a),2])
            f = peak(pred[u][:,ix(a),2])
            return (p*f).sum(-1).mean(1)
        line(a,(avg(err['copy']),avg(base)),(avg(ours),avg(base)),hit('winner'),hit('mean'))
    print('Paired J(Q). Forecast, observed, bias forecast-observed, MSE vs zero, sign accuracy, sign if always positive, slope')
    for a in FULL[1:]:
        v = j(obs[:,:,2],a)
        x = j(pred['winner'][:,:,2],a)
        line(a,x,v,x-v,((x-v)**2,v*v),.5+.5*np.sign(x*v),.5+.5*np.sign(v))
        print(' slope',calibration(x,v))
        teacher = j(pred['teacher'][:,:,2],a)
        line(' sign gain vs positive, MSE gain vs teacher normalized to zero',
             .5*(np.sign(x*v)-np.sign(v)),((v-teacher)**2-(v-x)**2,v*v))
    print('After the same early lesson, predict J(Q) on stream B from stream A at 8192. Mean, MSE ratio vs zero, sign, A/B sign agreement')
    bq = e['ct_spectra'][:,len(KEYS):,2]
    for a in REPEAT[1:]:
        u,v,x = j(obs[:,:,2],a),j(bq,a),j(pred['winner'][:,:,2],a)
        line(a,v,((x-v)**2,v*v),.5+.5*np.sign(x*v),.5+.5*np.sign(u*v))
    print('Risk. Per task MSE of mean and relative MSE by model over all A, N and E pairs')
    target = dict(wrong=late['freq'][:,:,-1],**roles(q['leaders']))
    print('columns',METHOD)
    for k,y in target.items():
        r = risk[k]-y[:,:,None]
        g = r[:,1:3]-r[:,3:5]
        for name,part in [('all',r),('N',r[:,:1]),('E',g)]:
            v = (part*part).mean((1,3))
            print(k,name,round(float(v[:,0].mean()),7),np.round(v.mean(0)/v[:,0].mean(),4))
            line(' all/mean, gain over now, gain over geometry',
                 (v[:,-1],v[:,0]),(v[:,METHOD.index('now')]-v[:,-1],v[:,0]),
                 (v[:,-2]-v[:,-1],v[:,0]))


def causal_report(q):
    print('Noise response on exact choices, direction-independent. Columns',RESP)
    for a in FULL:
        line(a,*q['effects'][:,ix(a)].mean(1).T)
    print('All A. Spectral SSE, cosine, relative matrix error, clipped SSE, blind sign/one/both/wrong, old sign, blind one given clean wrong')
    for k,name in enumerate(MODELS):
        p = q['blind'][:,:,k].sum(1)
        line(name,*q['mse'][:,:,k].mean(1).T,(p[:,1],p[:,0]),(p[:,2],2*p[:,0]),
             (p[:,3],p[:,0]),(p[:,5],p[:,4]),(p[:,7],p[:,6]),(p[:,9],2*p[:,8]))
    den = q['blind'][:,:,0,0].sum(1)
    print('All A. Clean-input prediction of perturbed answer. Recall, precision, F1, wrong recall, joint on gap, kept, all exact')
    for k,name in enumerate(LOCAL):
        v = q['local'][:,:,k].sum(1)
        line(name,(v[:,3],v[:,1]),(v[:,3],v[:,2]),(2*v[:,3],v[:,1]+v[:,2]),
             (v[:,4],v[:,6]),(v[:,7],den),(v[:,8],v[:,9]),(v[:,0],v[:,1]+v[:,9]))
    print('Smooth operator by arm. Magnitude Q, split spectral SSE, cosine, sign/one/wrong, local F1/wrong recall')
    for a in FULL:
        i = ix(a)
        p = q['blind'][:,i,0].sum(1)
        v = q['local'][:,i,0].sum(1)
        h = q['power'][:,i]
        gap = ((h[:,:,2]-h[:,:,3])**2).sum(-1)
        line(a,q['magnitude'][:,i].mean(1),gap.mean(1),q['mse'][:,i,0,1].mean(1),
             (p[:,1],p[:,0]),(p[:,2],2*p[:,0]),(p[:,5],p[:,4]),
             (2*v[:,3],v[:,1]+v[:,2]),(v[:,4],v[:,6]))
    print('Designated counts. Pairs, pairs differing, wrong destinations, top hit on wrong, actual changes, guessed changes, correct changes')
    allp = q['blind'][:,:,0].sum((0,1))
    v = q['local'][:,:,0].sum((0,1))
    print(np.r_[(v[1]+v[9])/2,allp[[0,4,5]],v[[1,2,3]]])
def wheels(late,q,e):
    a = e['wheel']
    read,lead,response = [a[:,:,l:l+4] for l in (0,4,8)]
    def classes(w):
        valid = coherent(w)
        t = w[:,:,0]
        return np.stack((valid&(t<=65),valid&(t>65)&(t<135),valid&(t>=135),~valid),-1)
    print('Continuous old-slot steps. Low, middle, near flip, incoherent, in O / maximum / Q; all angles include incoherent cases')
    for fam in FULL:
        i = ix(fam)
        for target,tag in zip([read,lead,response],['O','M','Q']):
            line(fam+' '+tag,*classes(target[:,i]).mean(1).T,*target[:,i].mean(1).T)
    print('Signed movement of old angles from low to high, all cases. O M Q raw_R gated_R. Also O low and flip share in low/high arms')
    for fam in FULL[1:]:
        i = ix(fam)
        x = a[:,i][:,:,[0,4,8,12,13]]
        u = x.reshape(len(x),2,-1,5).mean(2)
        c = classes(read[:,i]).reshape(len(x),2,-1,4).mean(2)
        line(fam,*(u[:,1]-u[:,0]).T,c[:,0,0],c[:,1,0],c[:,0,2],c[:,1,2])
    print('O class counts, clean accuracy, won all six, Q coherent fraction, Q class match, M class match, R, gated R and Q angles')
    for fam in ('N','E','W','R','G','O','I','P'):
        i = ix(fam)
        for k,mask in enumerate(np.moveaxis(classes(read[:,i]),-1,0)):
            if not mask.any():
                print(fam,k,0)
                continue
            x = a[:,i][mask]
            v = [late['task'][:,i,-1,0][mask],q['leaders'][:,i,0][mask].mean(1),coherent(response[:,i])[mask],
                 classes(response[:,i])[mask,k],classes(lead[:,i])[mask,k],x[:,12],x[:,13],x[:,8]]
            print(fam,k,mask.sum(),np.round([t.mean() for t in v],5))
    print('Absolute gap in pooled cosine angles, all A and N. O–Q, O–M, O–S, raw–Q, gate–Q')
    h = late['ang'][:,:,-1]
    theta = q['angle']
    for label,i in [('all',list(range(len(KEYS)))),('N',[0])]:
        line(label,*[np.abs(x[:,i]-y[:,i]).mean(1) for x,y in
                     [(h[:,:,3],theta),(h[:,:,3],h[:,:,2]),(h[:,:,3],h[:,:,0]),(a[:,:,12],theta),(a[:,:,13],theta)]])


def present(dev=False):
    folder = WORK/'mini' if dev else HERE
    n = 16 if dev else N
    cut,mid,late,q,e,pred,risk = restore(dev,n,folder)
    repeat = subset(read_archive(folder,'trajectory'),'repeat')
    print('Descriptive. Pointwise percentile intervals over starts. N',n,'reference arms',KEYS)
    history(cut,mid,late,e)
    destination(late,repeat,q,e)
    forecasts_report(late,q,e,pred,risk)
    causal_report(q)
    wheels(late,q,e)


if __name__=='__main__':
    assert sys.argv[1] in ('dev','held')
    present(sys.argv[1]=='dev')
