from trial import DIR,directions,sys,hashlib,np,field,time
from az.panel import choices
from scipy.special import log_ndtr

def study(i,name,ws,small):
    p=DIR/f'f-{name}.npz'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==(DIR/'forecast.log').read_text().splitlines()[i].split()[1]
    np.testing.assert_array_equal(ws,np.load(p)['w'])
    g=np.random.default_rng(5691000+i)
    N=2**14
    y=np.zeros((2,len(ws),4),dtype=np.int64)
    for h in range(2):
        for j in range(1 if small else 128):
            x=g.normal(size=(N,10))
            pred,actual=choices(ws,x)
            hi,sec,third=np.sort(x,axis=1)[:,-3:].T[::-1]
            m,s,t=x.argsort(axis=1)[:,-3:].T[::-1]
            d=-log_ndtr(-hi)+log_ndtr(-sec)
            low=-log_ndtr(-sec)+log_ndtr(-third)
            rival=np.where(d<low,m,t)
            np.testing.assert_array_equal(sec,x[np.arange(N),s])
            np.testing.assert_array_equal(s,actual)
            if not j:
                for w,r in zip(ws,pred):
                    v=field.unpack(w,16,10)
                    z=field.states(v,x[:2048])[1]
                    np.testing.assert_array_equal(z.argmax(1),r[:2048])
            y[h,:,0]+=N
            y[h,:,1]+=(pred==s).sum(1)
            y[h,:,2]+=(pred==rival).sum(1)
            y[h,:,3]+=((pred!=s)&(pred!=m)&(pred!=t)).sum(1)
    return y
def report():
    y=[];p=[]
    for name,ws in directions():
        obs=np.load(DIR/f'y-{name}.npy');q=obs.sum(0)
        assert (q[:,0]==2**22).all()
        a=np.load(DIR/f'f-{name}.npz')['p']
        print(name,'model acc, other over errors, low chosen, forecast all pairs, full')
        print(np.stack([q[:,1]/q[:,0],1-q[:,2]/(q[:,0]-q[:,1]),q[:,3]/q[:,0],a[:,3,0,3],a[:,3,1,3]],1).round(5))
        y.append(obs[:,:,1]/obs[:,:,0]);p.append(a)
    y,p=np.array(y),np.array(p)
    def compare(p,y):
        e=p-y[...,None,None,None]
        risk=(e[:,0]*e[:,1]).mean((0,1))
        print('bias',e.mean((0,1,2)).round(5))
        print('rmse',np.sqrt(np.maximum(0,risk)).round(5))
        print('break-even arithmetic millions', (2880*(y[:,0]*(1-y[:,1])).mean()/risk/1e6).round(2))
    compare(p[:,None,1:],y[:,:,1:])
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:
        small=sys.argv[1]=='check'
        for i,(name,ws) in enumerate(directions()):
            t=time.process_time()
            y=study(i,name,ws,small)
            if small: print(y);break
            with (DIR/f'y-{name}.npy').open('xb') as f:np.save(f,y)
            print(i,name,round(time.process_time()-t,2),flush=True)
