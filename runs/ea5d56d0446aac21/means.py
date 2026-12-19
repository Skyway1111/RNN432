"""Same held trajectories: distinguish the choice at average weights from average choices."""
import sys,time
from reach import *

def collect(g,count):
    z=data(g,'realized')
    preds=np.load(TMP/f'reach{g}.npz')['pred']
    assert digest(preds)==z['known']
    records=[]
    start=time.monotonic()
    for i in range(count):
        p=Prefix(raw(g)[0][i,0].astype(float),draw(g,i,7,z['size']),sz(g)[0])
        banks=predict(g,i,None,True)
        np.testing.assert_array_equal(banks.mean(1),preds[i,:,0])
        np.testing.assert_array_equal(banks[:,0],preds[i,:,2])
        now=[]
        for j,bank in enumerate(banks):
            scores=p.sweep([p.base,p.base,*[p.full(m)[0] for m in bank]])[0][1:,:,:3].mean(1)
            np.testing.assert_allclose(scores[0],z['scores'][i,j,7,:3],atol=1.e-12)
            now.append(scores)
        records.append(np.stack(now))
        if i==0 or (i+1)%16==0: print('mean choice',i+1,round(time.monotonic()-start,2))
    save((HOME if count==128 else TMP)/f'means{g}.npz',y=np.stack(records))

def show(g):
    z=data(g,'realized')
    q=data(g,'means')['y']
    B=boot(len(q),5209980+g)
    print('Same simulated optimizer paths. Squared error of start-level change / zero, forecast minus actual bias, sign.')
    for j,t in enumerate(H):
        y=z['scores'][:,j,0,:3]
        u=z['scores'][:,j,5,:3]
        v=q[:,j].mean(1)
        print('horizon',t)
        for k,name in enumerate(('G','A','switch')):
            ref=B@(y[:,k]**2)
            def score(x):
                return (band(ratio(B@((x[:,k]-y[:,k])**2),ref)),
                        band(B@(x[:,k]-y[:,k])),fmt(sign(x[:,k],y[:,k]).mean()))
            print(name,'mean weights',*score(u),'mean outputs',*score(v),
                  'MSE fraction of weight average',band(ratio(B@((v[:,k]-y[:,k])**2),B@((u[:,k]-y[:,k])**2))))

if __name__=='__main__':
    if sys.argv[1]=='report': show(int(sys.argv[2]))
    else: collect(*map(int,sys.argv[1:]))
