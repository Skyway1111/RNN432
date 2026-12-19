"""Independent recount and a complete rerun of a decisive pair of starts."""
from audit import *
from acquire import agenda, N
from choices import paired_mass
from pathlib import Path


def require_same(label,a,b):
    assert a.keys()==b.keys()
    for key,x in a.items(): np.testing.assert_array_equal(x,b[key],err_msg=label+' '+key)
    print('match',label,digest(*a.values()))


def literal(w,x,y):
    a=w[:2];R=w[2:6].reshape(2,2);O=w[6:].reshape(2,2)
    h=np.maximum(0,x[:,None]*a)
    f=np.maximum(0,h@R.T+y[:,None]*a)
    z=f@O.T
    return np.sign(z[:,1]-z[:,0]).astype(int)


def compare_pairs(pairs,seeds):
    """Independent hard labels and both logits on a Gaussian panel."""
    errors=[]
    for pair,seed in zip(pairs,seeds):
        x,y=rng(seed,5).standard_normal((2,16384))
        a,b=pair
        s=literal(a,x,y);t=literal(b,x,y)
        counts=np.bincount(9*(y<x)+3*(s+1)+t+1,minlength=18).reshape(2,3,3)
        z=paired_mass(geometry(a)[0],geometry(b)[0])
        errors.append(counts/len(x)-z)
    err=np.max(abs(np.mean(errors,0)))
    print('direct signed response 2x3x3 mean error max',err)
    assert err<.003


def recount(panel,e,f):
    from choices import compare
    total=0
    p1=load(HERE/'base.npz')
    z=load(HERE/'event.npz')
    np.testing.assert_array_equal(z['warm'][:,0],p1['w'][:,13,list(BASE).index('Z')])
    np.testing.assert_array_equal(z['later'][:,:,0],p1['w'][:,14:,list(BASE).index('Z')])
    assert np.array_equal(np.minimum(p1['first'][:,0,list(BASE).index('Z')],WARM+1),e['t'])
    print('all first reversal times and Z checkpoints agree cut vs event')
    for kind in ('base','event','ordinary','altbase','alternate'):
        path=HERE/(kind+'.npz')
        if not path.exists():continue
        a=load(path)
        if 'warm' in a:
            w=np.stack([a['release'],a['warm'],a['end']],axis=1)
            np.testing.assert_array_equal(a['later'][:,-1],a['end'])
        else:
            w=a['w'][:,[13,-1]]
        err=max(compare_geometry(r) for r in w.reshape(-1,10))
        n=w.size//10
        print(kind,'verified rational supports & six masses',n,'max error',err)
        total+=n
        assert err<2e-13
    print('total independent exact decisions',total)
    for u in (13,-1):
        compare_pairs(p1['w'][:,u,[list(BASE).index('Z'),list(BASE).index('F')]],panel['seed'])
    for part in ('release','warm','end'):
        compare_pairs(z[part][:,[NAMES.index('d12'),NAMES.index('d-12')]],panel['seed'])


def replay(n=2):
    build();kernel_polar()
    panel,e,f=agenda(HERE)
    for key,expected in {
        'screen':'693a6847ee8269a5d609d00550bbc3f8ff5e855b4b21a4fa8d7e0d6ce4c93e9d',
        'ordinary_prefix':'31b64302fa5815a9ec092ebde3f24288deba1a6feb9a8402c00b018f9113ee53',
        'events':'f5692d7c655ccb39f78b14b86683615e8ef57ad858aba515f2b09deadc70c41d',
        'predictions':'29973b25b62f7ccfc3b36b02188dcbb535715a542488c72a432ad058f0668b02'}.items():
        z=load(HERE/(key+'.npz'))
        assert digest(*z.values())==expected
        print('frozen',key,expected)
    for nm in ('screen','ordinary_prefix'):
        q=load(HERE/(nm+'.npz'))
        if nm=='screen':
            starts=np.stack([tiny.initial(i) for i in range(1820000,1823328)])
            pp,ii=design(starts)
            np.testing.assert_array_equal(np.flatnonzero(ii>=0)+1820000,q['seed'])
            np.testing.assert_array_equal(starts[ii>=0],q['start'])
            a=pp[ii>=0]
            np.testing.assert_array_equal((a[:,0]==0).astype(int),q['branch'])
            np.testing.assert_array_equal(a.sum(1),q['p'])
        else:
            np.testing.assert_array_equal(np.arange(1828000,1828256),q['seed'])
            np.testing.assert_array_equal(np.stack([tiny.initial(int(i)) for i in q['seed']]),q['start'])
        sides=np.array([support(x) for x in q['state'][:,0]])
        np.testing.assert_array_equal(sides,q['side'])
        print('selection check',nm,'inputs',len(sides))
    require_same('forecasts',make_predictions(panel,e),f)
    for label,prefixes in [('T',panel),('ordinary',load(HERE/'ordinary_prefix.npz'))]:
        items=[row(prefixes,i) for i in range(n)]
        jobs=[tuple(r[key] for key in ('seed','start','branch','p')) for r in items]
        reruns=stack(list(paired(prefix,jobs)))
        require_same('prefix '+label,reruns,{k:x[:n] for k,x in prefixes.items()})
        if label=='T':
            hits=stack(list(paired(event,items)))
            require_same('event stops',hits,{k:x[:n] for k,x in e.items()})
    for kind in ('base','event','ordinary','altbase','alternate'):
        path=HERE/(kind+'.npz')
        if not path.exists(): continue
        q=load(path)
        p=load(HERE/'ordinary_prefix.npz') if kind=='ordinary' else panel
        r=stack(list(paired(lambda i:special(kind,row(p,i),row(e,i),row(f,i)),range(n))))
        require_same(kind,r,{k:x[:n] for k,x in q.items()})


def transfer_checks():
    from native import cohort, prediction
    kernel_polar()
    for label in ['ordinaryN','ordinaryNZ','selectedN','moreN']:
        panel,_=cohort(label,HERE)
        e=load(HERE/f'{label}_stop.npz')
        f=load(HERE/f'{label}_forecast.npz')
        np.testing.assert_array_equal(panel['seed'],e['seed'])
        ids=np.flatnonzero(e['t']<=WARM-512)
        jobs=[(row(panel,i),row(e,i)) for i in ids]
        h=list(paired(lambda q:transition(*q),jobs))
        rows=[(x,t,u,c) for (x,t),u,c in zip(jobs,h,np.roll(h,-1))]
        require_same(label+' forecasts',stack(list(paired(prediction,rows))),f)
    for stream in [1,8]:
        q=load(HERE/f'link_out{stream}.npz')
        w=np.concatenate([q['initial'],q['land'][:,-1],q['warm']],axis=1).reshape(-1,10)
        err=max(compare_geometry(r) for r in w)
        print('P7 stream',stream,'verified rational supports and masses',len(w),'max error',err)
        assert err<2e-13


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    what=sys.argv[1:] or ['replay','recount','transfer']
    if 'replay' in what: replay()
    if 'recount' in what: recount(*agenda(HERE))
    if 'transfer' in what: transfer_checks()
