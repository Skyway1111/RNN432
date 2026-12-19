from carrier_train import *
import os
house=root/'assign'
house.mkdir(exist_ok=True)
TEST=range(881000,881128)
BLOCKS=(256,512,1024,1536,2048,3072,4096)
CUT=2048
TAPS=(*BLOCKS,6144,8192,12288,16384,24576,32768,49152,65536)
TIMES0=np.asarray(TAPS)
def fname(s,tag):return house/f'{s}-{tag}.npz'
def write(dst,**args):
    tmp=dst.with_suffix('.tmp.npz')
    np.savez(tmp,**args)
    tmp.replace(dst)
def walk(start,move,method='P',rescale=False):
    p=start.copy()
    data=design(method)
    m=v=0.
    times=response.rates(16,0,BLOCKS[-1]).reshape(-1,2).sum(1)
    result=[]
    for j,rate in enumerate(times):
        t=2*(j+1)
        g,_=field.direction(field.unpack(p,*DEF),data[j],'N')
        m=(.9**2)*m+(1-.9**2)*g
        v=(.999**2)*v+(1-.999**2)*(g*g)
        live=move if t<=CUT else 1.
        epsilon=1e-8/live if rescale else 1.e-8
        step=(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+epsilon)
        p=p*(1.-.001*rate)+rate*step*live
        if t in BLOCKS:result.append(p)
    return np.stack(result)
def forecast(s,w):
    base=walk(w,1.)
    pair=candidate(base[-2])
    data=[base]
    for arm in groups[1:]:
        move=scales(pair,arm)
        data.append(walk(w,move,rescale=arm.startswith('G')))
    alt=walk(w,1.,method='I')
    pred=np.stack(data)
    assert np.isfinite(pred).all() and np.isfinite(alt).all()
    return dict(init=w,pair=pair,pred=pred,alt=alt,arms=groups,times=BLOCKS)
def smoke(s=828000):
    w=zoo.flat(zoo.initialize(s))
    tic=process_time()
    out=forecast(s,w)
    print('cpu',process_time()-tic,flush=True)
    ref=np.load(root/'bc-P.npy')[s-828000,0]
    np.testing.assert_array_equal(out['pred'][0,[1,2,4,5,6]],ref)
    np.testing.assert_array_equal(out['pair'],preselect(s))
    for arm in ('G+','G-'):
        u=scales(out['pair'],arm)
        h=field.unpack(w/u,*DEF)
        step,fn=bf.batches('P')
        obs=field.forecast(h,'N',BLOCKS[:5],block=step,design=fn,seed=0)
        np.testing.assert_allclose(obs*u,out['pred'][groups.index(arm),:5],atol=1.e-12)
    for arm in groups[:5]:
        f=np.load(folder/f'{s}-{arm}-8192-2048-1.0-1.npz')
        p=f['states'][:,0]
        print(arm,'pair',out['pair'],'actual and forecast')
        for z in (p,out['pred'][groups.index(arm),[2,4,6]]):
            print(np.array([[signal(q)[k].argmax() for k in ['instant','size','leverage','error']] for q in z]).T)
    print('prefix and rescaling checks passed',process_time()-tic,flush=True)
def collect(seeds):
    tic=process_time()
    for method in ('P','I'):design(method)
    jobs=[(s,zoo.flat(zoo.initialize(s))) for s in seeds]
    for i,(s,w) in enumerate(jobs):
        target=fname(s,'pred')
        if not target.exists():write(target,**forecast(s,w))
        print('saved',s,process_time()-tic,flush=True)
def digest(seeds):
    h=sha256()
    for s in seeds:
        f=dict(np.load(fname(s,'pred')))
        for k in sorted(f):
            h.update(k.encode());h.update(f[k].tobytes())
    print(len(seeds),'all predictions',h.hexdigest())
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='smoke':smoke()
    if cmd=='collect':collect(TEST[int(sys.argv[2])::int(sys.argv[3])])
    if cmd=='digest':digest(TEST)
