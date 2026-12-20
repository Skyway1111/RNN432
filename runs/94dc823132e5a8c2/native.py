"""Exploratory common training CE control. One angle for each branch."""
import sys
from time import process_time
from design import *
from report import Stats

def matched(w,native,g,x,f):
    y=labels(x)
    delta=native-w
    center,radius=center_step(delta,g)
    center+=w
    q=basis(g[R],delta[R],gradient(center,x,y)[R])
    dirs=propose(f['scores'],f['sham'],q)[:4]
    goal=loss(native,x,y)
    def at(v,theta):
        z=center.copy()
        z[R]+=radius*(np.cos(theta)*v+np.sin(theta)*q[:,2])
        return z
    def contrast(v,a): return loss(at(v,a),x,y)-goal
    bracket=np.array([contrast(dirs[0],a) for a in (-np.pi/2,np.pi/2)])
    if bracket.prod()>0: return None,bracket
    ends=[]
    for axis in dirs:
        for u in (axis,-axis):
            val=contrast(u,0)
            lo,hi=(-np.pi/2,0) if val*bracket[0]<=0 else (0,np.pi/2)
            theta=brentq(lambda a:contrast(u,a),lo,hi,xtol=1.e-13)
            ends.append(at(u,theta))
    z=np.stack(ends)
    chord=np.linalg.norm(z[::2]-z[1::2],axis=1)/(2*radius)
    # Compare native CE and geometry with independent torch recurrence.
    import torch
    from verify import logits
    b=torch.tensor(x)
    label=torch.argsort(b,dim=1,stable=True)[:,-2]
    def value(w):
        return torch.nn.functional.cross_entropy(logits(torch.tensor(w),b),label).item()
    ref=value(native)
    err=np.array([max(abs(np.linalg.norm(z-w,axis=1)-np.linalg.norm(delta))),
                  np.ptp(np.linalg.norm(z-native,axis=1)),max(abs((z-native)@g)),
                  max(abs(value(v)-ref) for v in z)])
    assert err.max()<1.e-9,err
    return (z,chord,err),bracket

def run(count):
    from score import scores
    p=load(HOME/'prior_main.npz')
    d=load(HOME/'live_main.npz')
    w=load(HOME/'starts.npz')['states'][:,1,0].astype(float)
    ids=[]; out=[]; checks=[]; effect=[]; val=[]; chord=[]; brackets=[]
    tic=process_time()
    for i in range(count):
        x=stream(i,32768,3).standard_normal((1024,10),dtype=np.float32).astype(float)
        native=d['after'][i,0]
        f={k:p[k][i] for k in ('scores','sham')}
        z,bracket=matched(w[i],native,d['grad'][i],x,f)
        brackets.append(bracket)
        if z is None: continue
        arms,ratio,resid=z
        ids.append(i); checks.append(resid); chord.append(ratio)
        xp=stream(i,32768,22).standard_normal((4096,9))
        xv=stream(i,32768,23).standard_normal((16384,10))
        yv=labels(xv)
        # Use identical fresh panels to estimate the change due to this extra constraint.
        models=np.vstack([arms,d['allarms'][i,:4].reshape(-1,432),native])
        out.append(scores(models,xp)[0])
        val.append([loss(v,xv,yv) for v in models])
        effect.append(arms[:,R]-native[R])
        if (i+1)%40==0: print('native equal CE',i+1,'CPU',process_time()-tic)
    print('common bracket',len(ids),'of',count,'max errors',np.max(checks,axis=0))
    if count==len(w):
        store(HOME/'native.npz',ids=np.array(ids)+FIRST,brackets=np.array(brackets),changes=np.array(effect),
              outcomes=np.stack(out),err=np.stack(checks),chord=np.stack(chord),ce=np.stack(val))

def report():
    z=load(HOME/'native.npz')
    print('\nExploratory native-CE check. Same step and edit norms, initial slope and post CE as native.')
    print('Bracketed',len(z['ids']),'of',len(z['brackets']),'failed ids',
          FIRST+np.where(z['brackets'].prod(1)>0)[0])
    print('max step, edit, slope, torch loss gaps',z['err'].max(0))
    print('chord / antipodal ratio min median by arm',np.min(z['chord'],0),np.median(z['chord'],0))
    s=Stats(len(z['ids']),5499100)
    y=z['outcomes']; c=z['ce']
    dif=y[:,:-1:2]-y[:,1::2]
    v=c[:,:-1:2]-c[:,1::2]
    for k,arm in enumerate(NAMES[:4]):
        print(arm,'G A B valCE',*[s.mean(a) for a in dif[:,k,:3].T],s.mean(v[:,k]))
        print('same panel change vs paired CE',*[s.mean(a) for a in (dif[:,k,:3]-dif[:,4+k,:3]).T])

if __name__=='__main__':
    if sys.argv[1]=='report': report()
    else: run(int(sys.argv[1]))
