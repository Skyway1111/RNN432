"""Freeze the complete forecast panel, then generate separate physical and raw references."""
from additional import *
from variants import add

def load_prediction(i,w,ids):
    with np.load(loc('forecast',i)) as z:
        np.testing.assert_array_equal(z['w'],w)
        np.testing.assert_array_equal(z['ids'],ids)
        return z['p'],z['work'],z['clocks']

def lock():
    c,x,names,q=rules()
    assert fingerprint(c,x,q)=='c312ce80823835223c1ded3b004f0335b467f2ca8d31c268b58e8db852582f8d'
    names,q=add(names,q)
    print('Geometry',fingerprint(c,x,q))
    hashes=[]
    for i,(b,j,s,w) in enumerate(cases()):
        ids=ids_for(i,q)
        p,work,_=load_prediction(i,w,ids)
        h=fingerprint(w,c[ids],p,work)
        with np.load(loc('controls',i)) as z:
            v=fingerprint(z['value'][:,:4],z['c'],z['p'],z['work'])
        print(i,NETS[b],j,SCALES[s],h,v)
        hashes.append([h,v])
    hashes=np.array(hashes)
    print('Panel hash',fingerprint(hashes))
    np.savez(TMP/'lock.npz',hashes=hashes,c=c,x=x,names=names,q=q)

def reference(i,w,c,b,j,s,short=False):
    grid=[]
    raw=[]
    for t in range(2):
        grid.append(physical(w,c,DRAWS,rng(5542000+b,j,s,t)))
        raw.append(direct(w,2**16 if short else RAW,rng(5543000+b,j,s,t)))
    return np.stack(grid).astype(np.uint8),np.array(raw)

def run(first,last,stride=1):
    with np.load(TMP/'lock.npz') as z:
        hashes,c,q=z['hashes'],z['c'],z['q']
    for i,(b,j,s,w) in enumerate(cases()):
        if i not in range(first,last,stride): continue
        a=time.process_time()
        ids=ids_for(i,q)
        p,work,clocks=load_prediction(i,w,ids)
        assert fingerprint(w,c[ids],p,work)==hashes[i,0]
        grid,raw=reference(i,w,c[ids],b,j,s)
        np.savez(loc('truth',i),grid=grid,raw=raw)
        print('reference',i,'CPU',round(time.process_time()-a,2),fingerprint(grid,raw))

def pilot():
    c,x,names,q=rules()
    w=read_model(1)+.004*rng(5540031).normal(size=432)
    g,y=reference(98,w,c[:16],0,0,9,True)
    assert g.shape==(2,16,240,7,3) and g.max()<=DRAWS and y.min()>0
    print('pilot counts',g.shape,y)

if __name__=='__main__': globals()[sys.argv[1]](*map(int,sys.argv[2:]))
