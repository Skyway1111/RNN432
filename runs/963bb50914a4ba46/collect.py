"""Archive all raw hit counts, pressure shifts, final state digests and swap fractions."""
from common import *
import json,sys

def collect(prefix,n,seal):
    records=[]
    for i in range(n):
        with np.load(cache/f'{prefix}{i}.npz') as data:
            if 'upper_prefix' in seal[str(i)]:
                assert digest(data['prefix'])==seal[str(i)]['upper_prefix']
            arrays={k:data[k] for k in ('hits','shifts','rates','arms','end')}
            if prefix=='extra':
                main=np.load(cache/f'main{i}.npz')
                assert np.array_equal(main['prefix'],data['prefix'])
                assert np.all(arrays['hits'][:,:20]==main['hits'][0,:20])
            assert np.all(arrays['hits'][:,:20]==arrays['hits'][0,:20])
            assert np.all(arrays['hits']>0) and np.all(arrays['hits']<=NTEST)
            records.append(arrays)
    out={k:np.stack([row[k] for row in records]) for k in records[0]}
    assert np.all(out['arms']==out['arms'][0])
    out['arms']=out['arms'][0]
    length=len(out['arms'])//2*2
    assert np.allclose(out['shifts'][:,:length:2],-out['shifts'][:,1:length:2],atol=1e-10)
    assert np.allclose(out['rates'][:,:length:2]+out['rates'][:,1:length:2],1)
    if prefix=='main':
        assert np.array_equal(out['rates'][:,0],out['rates'][np.arange(n)^1,2])
    print(prefix,n,out['arms'],'hits SHA',digest(out['hits']))
    return {prefix+'_'+k:v for k,v in out.items()}

def bundle(n=N,m=CONTROL,dest=root/'raw.npz'):
    seal=json.loads((cache/'seal.json').read_text())
    data=collect('main',n,seal)
    if m:
        data.update(collect('extra',m,seal))
    np.savez_compressed(dest,**data)

if __name__=='__main__': bundle(*map(int,sys.argv[1:]))
