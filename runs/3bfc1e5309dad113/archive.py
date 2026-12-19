"""Pack the minimum data needed to replay every forecast, decision and summary."""
import sys
import numpy as np
from spec import ARMS,CACHE,FIRST,MASKS,ROOT,STEPS,digest,load,save

COUNT=48
SEEDS=np.arange(FIRST,FIRST+COUNT)
ARCHIVE=ROOT/'snapshots.npz'


def gather(stage,n=COUNT):
    starts=[load(stage,int(s)) for s in SEEDS[:n]]
    return {k:np.stack([a[k] for a in starts]) for k in starts[0]}


def validate(stage,rows):
    print(stage,len(rows[next(iter(rows))]))
    for k,v in rows.items():
        print(k,v.shape,v.dtype,digest(v))
    if stage=='pred':
        d=rows['masks']
        assert d.shape[1:]==(len(MASKS),256)
        assert (d.sum(-1)==16).all() and not (d[:,0]&d[:,1]).any()
        np.testing.assert_array_equal(d[:,:2],d[:,-2:])
        np.testing.assert_allclose(rows['split'].sum(1),rows['delta'],atol=1e-15)
        one=.1*(.01*(.01**(2*16384/2**20)))*rows['pre']*rows['parts'].sum(1)
        np.testing.assert_allclose(rows['delta'][:,0],one,atol=2e-13)
        print('modes beyond frozen stability count/starts',rows['unstable'].sum(),
              np.count_nonzero(rows['unstable']))
    if stage=='out':
        assert rows['w'].shape[1:]==(len(ARMS),len(STEPS),432)
        assert np.isfinite(rows['w'][:,:8]).all() and np.isfinite(rows['w'][:,8:,:7]).all()
        assert np.isnan(rows['w'][:,8:,7:]).all()
        assert np.isfinite(rows['dose']).all()
        probe=rows['probe']
        assert (probe[:,:16,:7]==probe[:,0:1,:7]).all()
        assert (probe[:,16,:7]==probe[:,17,:7]).all()
        assert (probe[:,16,:7]!=probe[:,0,:7]).any((1,2)).all()


def freeze():
    for stage in ('fork','pred','hpred'):
        rows=gather(stage)
        validate(stage,rows)
        for key,value in rows.items():
            (CACHE/f'{stage}.{key}.digest').write_text(digest(value))
    assert not any((CACHE/f'out{s}.npz').exists() for s in SEEDS)
    assert not any((CACHE/f'hout{s}.npz').exists() for s in SEEDS)
    assert not any((CACHE/f'swap{s}.npz').exists() for s in SEEDS)
    print('No fresh suffix file present.')


def signfreeze():
    assert not any((CACHE/f'pol{s}.npz').exists() for s in SEEDS)
    rows=gather('ppred')
    validate('ppred',rows)
    for key,value in rows.items():
        (CACHE/f'ppred.{key}.digest').write_text(digest(value))
    print('No polarity treatment files present.')


def pack():
    z={'seeds':SEEDS}
    forecast=[]
    for stage in ('fork','pred','hpred','ppred','out','hout','swap','pol','dose'):
        rows=gather(stage)
        validate(stage,rows)
        for key,value in rows.items():
            if stage in ('fork','pred','hpred','ppred'):
                recorded=(CACHE/f'{stage}.{key}.digest').read_text()
                assert digest(value)==recorded
                forecast.append((stage,key,recorded))
            if not stage.endswith('pred'):
                z[stage+'_'+key]=value
    np.testing.assert_array_equal(z['hout_probe'],z['out_probe'][:,:6,:6])
    np.testing.assert_array_equal(z['swap_probe'],z['out_probe'][:,:2,:z['swap_probe'].shape[2]])
    np.testing.assert_array_equal(z['pol_probe'],z['out_probe'][:,:2,:z['pol_probe'].shape[2]])
    np.testing.assert_array_equal(z['dose_probe'],z['out_probe'][:,:3,:z['dose_probe'].shape[2]])
    np.savez_compressed(ARCHIVE,forecast=np.array(forecast),**z)
    print('Archive bytes',ARCHIVE.stat().st_size)


def recover():
    with np.load(ARCHIVE) as f:
        z=dict(f)
    np.testing.assert_array_equal(z.pop('seeds'),SEEDS)
    z.pop('forecast')
    for stage,keys in [('fork',('row','init','prev')),('out',('w','dose','probe')),('hout',('w','dose','probe')),('swap',('w','probe')),('pol',('w','probe')),('dose',('w','probe','dose'))]:
        values={k:z.pop(stage+'_'+k) for k in keys}
        validate(stage,values)
        for i,s in enumerate(SEEDS):
            save(stage,s,**{k:v[i] for k,v in values.items()})
    assert not z


def verify_predictions():
    with np.load(ARCHIVE) as f:
        records=f['forecast']
    for stage in ('fork','pred','hpred','ppred'):
        rows=gather(stage)
        validate(stage,rows)
        found={key:digest(value) for key,value in rows.items()}
        expected={k:v for name,k,v in records if name==stage}
        assert found==expected,stage
    print('All forecast digests identical to frozen pre-treatment records.')


if __name__=='__main__':
    {'freeze':freeze,'sign':signfreeze,'pack':pack,'recover':recover,
     'pred':verify_predictions}[sys.argv[1]]()
