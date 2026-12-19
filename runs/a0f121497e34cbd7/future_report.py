"""Compare a new training stream to a new primary site on exactly the same prefixes."""
from independent import NAMES,SECOND
from report import *


def verify(z,ids):
    raw = data(HERE/'second.npz')
    start = data(HERE/'ordinary.npz')
    ref = data(HERE/f'paired{END}.npz')
    a = list(z['arms'])
    n = len(ids)
    assert n==GROUP and tuple(a)==NAMES[:len(a)]
    np.testing.assert_array_equal(raw['arms'],z['arms'])
    np.testing.assert_array_equal(raw['steps'],RETURN)
    np.testing.assert_array_equal(raw['seeds'],SECOND)
    assert not set(SECOND).intersection(set(start['data_keys'].ravel()))
    x = np.vstack([raw['x'].reshape(-1,10),start['x'].reshape(-1,10)])
    assert len(np.unique(x,axis=0))==len(x)
    print('unique probes, original and redraw',len(x),'new keys',SECOND)
    assert np.isfinite(raw['w']).all()
    for l,name in enumerate(a):
        idx = list(ref['arms']).index(name)
        for k in ('c','cp','edge','E','Ep','model_acc'):
            np.testing.assert_array_equal(z[k][:,2*l],ref[k][:n,idx])
        for i in range(n):
            w = unpack(raw['w'][i,l,-1])
            v = Panel(2170000+i,PANEL)
            base = (forward(w,v.x)@w.Wo.T).argmax(1)
            np.testing.assert_array_equal(base,z['base'][i,2*l+1])
            c = ids[i,0]
            dx = forward(w,v.donor[:,:9])-forward(w,v.x[:,:9])
            best = (np.linalg.norm(dx,axis=0)*abs(w.Wh[c])).argmax()
            assert best==z['edge'][i,2*l+1,c]
    print('original assignments and redraw choices and senders exact',len(a)*n*PANEL)


def metrics(z,ids):
    n = len(ids)
    c,j,k,r = ids.T
    a = list(z['arms'])
    v = z['edge'][np.arange(n),:,c]
    pred = z['base']
    y = z['true'][:,:1]
    assert (z['true']==y).all()
    print('Independent continuations after 65536. n',n,'arms',a)
    def compare(u,v_):
        b,d = pred[:,u],pred[:,v_]
        err,err2 = b!=y[:,0],d!=y[:,0]
        same = (b==d)&err
        den = err.sum(1)+err2.sum(1)
        return dict(sender=(v[:,u]!=v[:,v_])*1.,receiver=(z['Ep'][:,u]!=z['Ep'][:,v_])*1.,
                    pulse=(z['cp'][:,u]!=z['cp'][:,v_])*1.,choice=(b!=d).mean(1),
                    exactWrong=2*same.sum(1)/den,errorOverlap=2*(err&err2).sum(1)/den)
    def summarize(label,q):
        for key,d in q.items():
            show(label+' '+key,mean(d))
    def average(p,q):
        return {k:(d+q[k])/2 for k,d in p.items()}
    redraw = {}
    for m,name in enumerate(a):
        u,w = 2*m,2*m+1
        redraw[name] = compare(u,w)
        summarize(name+' redraw',redraw[name])
        show(name+' redraw accuracy shift',mean(z['model_acc'][:,w]-z['model_acc'][:,u]))
    if 'K' not in a:
        return
    u,w = 2*a.index('J'),2*a.index('K')
    left,right = compare(u,w),compare(u+1,w+1)
    within = average(left,right)
    redo = average(redraw['J'],redraw['K'])
    crossed = average(compare(u,w+1),compare(u+1,w))
    summarize('mean within-stream J/K',within)
    summarize('mean J/K redraw',redo)
    summarize('treatment minus redraw',{k:within[k]-redo[k] for k in within})
    summarize('crossed minus redraw',{k:crossed[k]-redo[k] for k in within})
    d = (v==j[:,None])*1.-(v==k[:,None])
    contrast = (d[:,w:w+2]-d[:,u:u+2])/2
    show('signed J/K assignment original',mean(contrast[:,0]))
    show('signed J/K assignment independent',mean(contrast[:,1]))
    show('independent minus original',mean(contrast[:,1]-contrast[:,0]))
    show('signed lift average over both futures',mean(contrast.mean(1)))
    print('sender mismatch per stream, both, original only, redraw only, neither',
          np.bincount((left['sender']*2+right['sender']).astype(int),minlength=4)[::-1])
    print('signed lift counts original rows independent columns −1 to +1 by .5')
    print(np.histogram2d(*contrast.T,bins=np.arange(-1.25,1.5,.5))[0].astype(int))


def smoke():
    a = data(HERE/'active.npz')
    ids = a['ids'][:8]
    w = paired_array(STOP)
    seq = ['N','D','J','zJ','K','zK']
    rows = []
    for i,ix in enumerate(ids):
        panel = Panel(2170000+i,PANEL)
        vals = []
        for name in seq:
            q = markers(unpack(w[name][i]),panel,ix)
            vals.append({k:q[k] for k in ('c','cp','edge','E','Ep','model_acc','base','true')})
        rows.append(stack(vals))
    metrics(dict(stack(rows),arms=NAMES[:3]),ids)


if __name__=='__main__':
    if 'smoke' in sys.argv:
        smoke()
    else:
        d = data(HERE/'independent.npz')
        ids = data(HERE/'active.npz')['ids'][:GROUP]
        if 'verify' in sys.argv:
            verify(d,ids)
        metrics(d,ids)
