"""Exploratory. Attribute real decision changes to two independently defined test halves."""
from common import *
from transfer import AGES

lib.classify.argtypes=[f32,c_int,f32,i32]
lib.classify.restype=c_int

def choices(path=root/'choices.npz'):
    x=np.concatenate([gen(k,32) for k in (5603000,5603001)])
    target=x.argsort(axis=1,stable=True)[:,-2,:]
    def arg(w,h):
        y=np.empty(target.shape,dtype='i4')
        total=lib.classify(w,len(x),x,y)
        assert total==h.sum()
        assert np.array_equal((y==target).reshape(2,-1).sum(1),h)
        return y
    ref=sum(score(w,x)[0] for w in np.load(cache/'refw.npy'))/16
    result=[]; flips=[]
    for i in range(N):
        data=np.load(cache/f'main{i}.npz')
        w=data['w']; h=data['hits']
        a,b=np.split(sum(score(v,x)[0] for v in np.load(cache/f'vf{i}.npy'))*.5-ref,2)
        rich=np.concatenate([a>=b,a<b])
        assert rich.sum()==32768
        def split(y):
            return [np.count_nonzero(y&rich),np.count_nonzero(y&~rich)]
        for age in AGES:
            t=age//512-1
            y=[arg(ww[t],hh[t]) for ww,hh in zip(w,h)]
            ok=[u==target for u in y]
            result.append([split(u) for u in ok])
            flips.append([[split(y[j]!=y[j+1]),split(ok[j]&~ok[j+1]),split(~ok[j]&ok[j+1])] for j in (0,2)])
    z=np.array(result,dtype='u2').reshape(N,len(AGES),5,2)
    f=np.array(flips,dtype='u2').reshape(N,len(AGES),2,3,2)
    np.savez_compressed(path,counts=z,changes=f,ages=AGES)
    print('choices',digest(z),digest(f),'matched',z.size,'panel counts CPU',cpu())

if __name__=='__main__': choices()
