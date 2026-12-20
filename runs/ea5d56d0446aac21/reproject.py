"""Does imposing the extra final-loss constraint before normalizing the objectives matter?"""
from steer import *
from balance import equalize

def contrast(w,step,gradient,scores,noise,d,x,live):
    native=forks(step,gradient,scores,noise,d)[0].reshape(-1,2,len(w))
    center=native[0].mean(0)
    rr=slice(d,d+d*d)
    radius=float(np.linalg.norm(native[0,0]-center))
    before=native[3:5]
    post=grad(w+center,d,x)[rr]
    Q=np.linalg.qr(np.stack([gradient[rr],step[rr],post],1))[0]
    def projected(v): return unit(v-v@Q@Q.T)
    u=projected(scores)
    direct=unit(u[0]-u[1:])
    adjusted=direct if live else np.concatenate([projected(before[:,0,rr]-center[rr]),direct])
    revised=np.tile(center,(len(adjusted),2,1))
    revised[:,:,rr]+=radius*np.stack([adjusted,-adjusted],axis=1)
    if not live: return (revised[:,0,rr]-revised[:,1,rr])@scores.T
    y=np.concatenate([before,revised]).reshape(-1,len(step))
    return equalize(w,x,d,step,gradient,y,forwardloss)

def forecast(g,i):
    start=lock(g,i)
    d,n=sz(g)
    w=raw(g)[0][i,0].astype(float)
    noise=rng(key(g,i,2)).standard_normal(d*d)
    x=inputs(g,i,0,8).reshape(-1,n).astype(float)
    pred=contrast(w,start['estimate'],start['g0'],start['scores'],noise,d,x,False)
    return dict(pred=pred,scores=start['scores'])

def evaluate(g,i,a,repeat):
    from live import train
    d,n=sz(g)
    stream=5 if repeat else 3
    w=raw(g)[0][i,0].astype(float)
    delta,gradient,checks=train(g,i,stream)
    x=inputs(g,i,stream,1)[0].astype(float)
    noise=rng(key(g,i,2)).standard_normal(d*d)
    steps,resid,angles=contrast(w,delta[0],gradient,a['scores'][i],noise,d,x,True)
    panel=(5209000+i if g==7 else 5209450+i) if repeat else key(g,i,4)
    p=Prefix(w,rng(panel).standard_normal((4096,n-1)),d)
    models=[p.base,p.full(delta[0])[0],*[p.full(v)[0] for v in steps]]
    z=p.sweep(models)[0][1:].mean(1)
    b=np.array([binary(m,p) for m in models[2:]])
    ce=np.array([forwardloss(w+v,x,d) for v in steps])
    out=np.column_stack([z[:,:2],b,ce,z[:,18:21]]).reshape(4,2,-1)
    return dict(ests=out,resid=resid,angles=angles,step=steps)

def where(g,kind):
    return (HOME if g==7 else TMP)/f'project{g}{kind}.npz'

def run(g,kind,count):
    if kind!='forecast': a=dict(np.load(where(g,'forecast')))
    rows=[]
    start=time.monotonic()
    for i in range(count):
        z=forecast(g,i) if kind=='forecast' else evaluate(g,i,a,kind=='repeat')
        rows.append(z)
        if i==0 or (i+1)%16==0: print(kind,i+1,round(time.monotonic()-start,2))
    save(where(g,kind),ids=raw(g)[1][:count],**{k:np.stack([r[k] for r in rows]) for k in z})

def report(g):
    f=dict(np.load(where(g,'forecast')))
    for kind in ('live','repeat'):
        z=dict(np.load(where(g,kind)))
        B=boot(len(z['ids']),5209920+int(kind=='repeat'))
        print('exploratory order sensitivity',kind,len(z['ids']),z['ids'][[0,-1]])
        print('max residuals step, distance, directional loss, post loss',z['resid'].max(0))
        diff=z['ests'][:,:,0]-z['ests'][:,:,1]
        for j,name in enumerate(('late G-A','late G-B','early G-A','early G-B')):
            y=diff[:,j]
            k=j%2+1
            joint=(y[:,0]>0)&(y[:,k]<0)
            print(name,'G A B prediction',fmt(f['pred'][:,j].mean(0)),'actual',
                  *[band(B@v) for v in y.T[:3]],'joint',joint.sum(),band(B@joint))
            print('G parts pair last others',fmt(y[:,4:].mean(0)),'mean final cosine',np.cos(z['angles'][:,j]).mean())
        print('G-B change in G early minus late',band(B@(diff[:,3,0]-diff[:,1,0])))

if __name__=='__main__':
    if sys.argv[1]=='report': report(int(sys.argv[2]))
    else: run(int(sys.argv[2]),sys.argv[1],int(sys.argv[3]))
