"""Forecast files are immutable inputs to the independent validation pass."""
from grid import *
from compress import controls

J=3
RAW=2**22
DRAWS=8

def rules():
    c,x,names,q=nodes()
    tags,alt=controls(x,q)
    q=np.vstack([q,alt])
    assert np.all(abs(q.sum(1)-1)<1e-12)
    return c,x,names+tags,q

def cases():
    for j in range(J):
        for b in range(6):
            z=rng(5541000+b,j).normal(size=432)
            yield b,j,1,read_model(b)+.004*z

def loc(tag,i):
    return TMP/f'{tag}-{i:02d}.npz'

def fingerprint(*rows):
    h=hashlib.sha256()
    for x in rows:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()

def predict(i,w,c,ids=None):
    if ids is None: ids=np.arange(len(c))
    a=time.process_time()
    wall=time.perf_counter()
    pred=[]
    cost=[]
    clocks=[]
    for chunk in np.array_split(ids,(len(ids)+11)//12):
        t=time.perf_counter()
        p,work=forecast(w,c[chunk])
        clocks.extend([(time.perf_counter()-t)/len(chunk)]*len(chunk))
        pred.append(p)
        cost.append(work)
    p=np.concatenate(pred)
    work=np.concatenate(cost)
    sig=fingerprint(w,c[ids],p,work)
    np.savez(loc('forecast',i),w=w,ids=ids,p=p,work=work,clocks=clocks)
    print('forecast',i,'nodes',len(ids),'seconds CPU,wall',round(time.process_time()-a,2),round(time.perf_counter()-wall,2),sig)
    return sig

def run(first,last,stride=1):
    c,x,names,q=rules()
    print('RULES',names,(q!=0).sum(1),'SHA256 (c,x,q)',fingerprint(c,x,q))
    for i,(b,j,s,w) in enumerate(cases()):
        if i in range(first,last,stride): predict(i,w,c)

def smoke():
    c,x,names,q=rules()
    np.savez(TMP/'geometry.npz',c=c,x=x,names=names,q=q)
    for name,r in zip(names,q):
        print(name,'count,F<.5 count,mass,total variation,eff.n,mean R,T',int((r!=0).sum()),int(((r!=0)&(x[:,0]<.5)).sum()),r[x[:,0]<.5].sum(),abs(r).sum(),1/(r@r),r@(1-x[:,1:]**2))
    print('SHA256 (c,x,q)',fingerprint(c,x,q))
    w=read_model(4)+.004*rng(5540015).normal(size=432)
    predict(99,w,c,np.arange(0,len(c),33))

if __name__=='__main__': globals()[sys.argv[1]](*map(int,sys.argv[2:]))
