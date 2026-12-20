"""Keep forecasts, paired direct counts and operation summaries for a cheap rescore."""
import sys
import numpy as np
from law import D,TMP
from panel import J,C,sha,path


def gather(b,j,part):
    d={}
    if part=='primary':
        with np.load(path(b,j)) as a:
            raw={k:a[k] for k in a.files if k!='clock'}
            d['phash']=sha(raw)
            d['clock']=a['clock']
            for k,x in raw.items():
                if k.startswith('p'):
                    d[k]=x.astype(np.float32)
                elif k.startswith('c') and k!='ctx':
                    d[k]=x[:,:6].sum(1)
                    d['work'+k[1:]]=x.mean(0)
                else:d[k]=x
        with np.load(TMP/f'r{b}_{j}.npz') as a:
            x={k:a[k] for k in a.files}
            d['rhash']=sha(x)
            d.update(x)
    else:
        for kind in ['c','d']:
            with np.load(TMP/f'{kind}{b}_{j}.npz') as a:
                x={k:a[k] for k in a.files}
                d[kind+'hash']=sha(x)
                d.update(x)
        d['law']=np.load(TMP/f'm{b}_{j}.npy')
    return d


def pack(part,check=False):
    z=[gather(b,j,part) for b in range(6) for j in range(J)]
    out={k:np.array([d[k] for d in z]).reshape(6,J,*np.shape(x)) for k,x in z[0].items()}
    f=D/(part+'.npz')
    if check:
        with np.load(f) as a:
            for k,v in out.items():
                if k!='clock':np.testing.assert_array_equal(a[k],v)
        print('full replay verified',part)
    else:
        np.savez_compressed(f,**out)
        print('packed',part,f.stat().st_size,'bytes')
    out.pop('clock',None)
    print('archive hash excluding clocks',sha(out))


if __name__=='__main__':pack(*sys.argv[1:])
