"""Combine raw training results and audit support using independent rational sectors."""
import argparse

from check import sectors
from coverage import diagnostic, location, local_step
from experiment import *
from follow import pack as restored
from study import blocks, merge


def write(path, z):
    np.savez_compressed(path,**z)
    print(path.name, 'array SHA256', digest(*z.values()),'file SHA256',hashlib.sha256(path.read_bytes()).hexdigest())


def measure(z):
    y = z['endstate'][:,:,0]
    labels = sides(y)
    np.testing.assert_array_equal(labels,z['grid'][:,-1])
    np.testing.assert_array_equal(y,z['probe'][:,-1])
    quality = np.array([sectors(w) for w in y.reshape(-1,10)]).reshape(labels.shape+(3,))
    np.testing.assert_array_equal(labels,quality[:,:,0])
    print('Exact support matches all rational-sector unperturbed endpoints',labels.size)
    twin_side = sides(z['twin'])
    exact = np.array([sectors(w)[0] for w in z['twin'].reshape(-1,10)]).reshape(twin_side.shape)
    np.testing.assert_array_equal(twin_side,exact)
    print('Exact support matches all rational-sector twin endpoints',twin_side.size)
    z.update(quality=quality[:,:,1:],twin_side=twin_side)
    assert np.isfinite(z['stats']).all() and z['error'].max()<1.e-10


def package(root,dest,which,names):
    panel = dict(np.load(root/'panel.npz'))
    if which=='main':
        z = merge(blocks(root,'main'))
        np.testing.assert_array_equal(z['seed'],panel['seed'])
        assert z['grid'].shape==(768,64,len(ARMS))
        assert len(np.unique(z['seed'][:672]))==672
        np.testing.assert_array_equal(z['seed'][-96:],z['seed'][:96])
        np.testing.assert_array_equal(sides(panel['state'][:,0]),panel['side'])
        for i,s in enumerate(panel['state']):
            for k,x in score(s).items():
                np.testing.assert_array_equal(panel[k][i],x)
        measure(z)
        cover = diagnostic(panel,z)
        write(dest/'evidence.npz',dict(**panel,coverage=cover,location=location(panel),local=local_step(panel))|z)
    elif which=='alt':
        z = merge(blocks(root,'alt'))
        n = len(z['seed'])
        np.testing.assert_array_equal(z['seed'],panel['seed'][:n])
        assert z['grid'].shape==(n,64,len(names))
        measure(z)
        write(dest/'alternate.npz',dict(names=np.array(names),labels=panel['labels'][:n],**z))
    elif which=='follow':
        z = restored(root)
        np.testing.assert_array_equal(z['seed'],panel['seed'][:len(z['seed'])])
        np.testing.assert_array_equal(sides(z['end']),z['support'])
        if 'more' in z:
            np.testing.assert_array_equal(sides(z['more']),z['later'])
        for suffix,key in [('end','quality'),('more','late_quality')]:
            if suffix in z:
                w = z[suffix][:,-1]
                y = np.array([sectors(u) for u in w.reshape(-1,10)]).reshape(*w.shape[:-1],3)
                np.testing.assert_array_equal(y[:,:,0],sides(w))
                z[key] = y[:,:,1:]
                print('Restored exact support vs rational sectors at',suffix,w.size//10)
        write(dest/'restored.npz',z)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('stage',choices=['main','follow','alt'])
    p.add_argument('--dest',type=Path,default=HERE)
    p.add_argument('--modes',nargs='+',default=ARMS)
    s = p.parse_args()
    package(s.root,s.dest,s.stage,s.modes)
