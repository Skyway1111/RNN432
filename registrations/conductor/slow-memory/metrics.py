"""Raw weights, signed boundaries, and margin distances after testing a memory transplant."""
from hold import *
from paired_ci import Votes

def margin(x,y):
    x,y=np.broadcast_arrays(x,y)
    dims=x.shape[:-1]
    a,r,e=[],[],[]
    for w in (x,y):
        u=w.reshape(-1,10)
        a.append(u[:,:2])
        r.append(u[:,2:6].reshape(-1,2,2))
        e.append(u[:,6:8]-u[:,8:])
    a,r,e=map(np.stack,(a,r,e))
    total=flips=agree=0.
    for sign in (1.,-1.):
        m=(r@np.maximum(0,sign*a)[...,None])[...,0]
        z=np.arctan(-m/a).transpose(1,0,2).reshape(-1,4)
        q=np.column_stack([np.full(len(z),-np.pi/2),np.sort(z,axis=1),np.full(len(z),np.pi/2)])
        # The active set is constant on open intervals between these roots.
        mid=(q[:,:-1]+q[:,1:])/2
        mask=m[:,:,None]+a[:,:,None]*np.tan(mid[None,:,:,None])>0
        h=(mask*e[:,:,None]*m[:,:,None]).sum(-1)
        j=(mask*e[:,:,None]*a[:,:,None]).sum(-1)
        u,v=h[0]-h[1],j[0]-j[1]
        span=np.diff(q)
        c2=(span+np.sin(span))/2
        s2=(span-np.sin(span))/2
        para=u*np.cos(mid)+v*np.sin(mid)
        perp=v*np.cos(mid)-u*np.sin(mid)
        total+=np.sum(para**2*c2+perp**2*s2,1)/np.pi
        # Jointly active intervals have a single decision cutoff per model.
        t=np.arctan(-(m*e).sum(-1)/(a*e).sum(-1))
        idx=a.argmax(-1)[...,None]
        low=np.take_along_axis(-m/a,idx,-1)[...,0]
        high=np.take_along_axis(-m/a,1-idx,-1)[...,0]
        t=np.where(low<high,t,np.arctan(high))
        assert (a*e>0).all()
        flips+=np.abs(t[0]-t[1])/(2*np.pi)
        agree+=np.sum(np.where(mask.all((0,3)),(u*u+v*v)*span,0.),1)
    return tuple(q.reshape(dims) for q in (total,flips,agree))

def read():
    assert getsha()==(DIR/'lock').read_text()
    src=dict(np.load(DIR/'forecast.npz'))
    assert str(src['names'])==names
    t=src['seeds']
    assert all((DIR/f'o{s}.npz').exists() for s in t)
    def combine(k):
        rows=[dict(np.load(DIR/f'{k}{s}.npz')) for s in t]
        assert np.array_equal(t,[r['seed'] for r in rows])
        return {q:np.stack([r[q] for r in rows]) for q in rows[0]}
    pre,post=map(combine,'io')
    np.testing.assert_array_equal(pre['state'][:,-1],src['arms'][:,:2])
    print('sealed',getsha(),'post',digest(t))
    return src,pre,post

def digest(t):
    h=sha256()
    for s in t:h.update((DIR/f'o{s}.npz').read_bytes())
    return h.hexdigest()

def evaluate(src,pre,post,sims=20000):
    w0=src['arms'][:,:,0]
    n=len(w0)
    print('enrolled',n,'of',len(STARTS),'valid',src['valid'].sum(),'of',src['valid'].size)
    print('unstable/switch',*[z['bad'].sum() for z in (pre,post)],*[z['peak'].max() for z in (pre,post)])
    ci=Votes(n,3340200,sims)
    for k in [131072,139264]:
        e=pre['error'][:,CROSS.index(k)]
        ci.ratio('R/N risk '+str(k),e[:,1],e[:,0],1.55 if k==131072 else .9,None if k==131072 else 1.12)
    actual=np.concatenate([w0[:,None],post['state'][:,:,:,0]],axis=1)
    assert np.all(np.sign(actual[:,:,:,:2])==np.sign(w0[:,:1,:2])[:,None])
    geom=geo(actual)
    print('minimum overlap height',geom['l'].min())
    forecast=src['forecast'][:,-1]
    nd,flip,joint=margin(w0,w0[:,:1])
    print('fork RMS margin and switch vs ordinary, max joint slope discrepancy',names)
    print(np.sqrt(nd.mean(0)),flip.max(0),np.sqrt(joint.max(0)))
    get=names.index
    w=actual[:,-1]
    def energy(u):
        return ((u-u[:,1:2])**2).reshape(n,len(names),-1).sum(2)
    cur=energy(w0)
    methods={k:energy(u[:,-1]) for k,u in geom.items()}
    E=methods['w'];E0=ci.pool(E);err=E0/E0[:,:1]
    ci.mean('final mean S N-R',geom['S'][:,-1,0]-geom['S'][:,-1,1],-2.5,2.5)
    ci.show('final RMS N-R',np.sqrt(E0[:,0]/10),.09)
    for key,bound in [('U',.115),('V',.115),('Z',.40),('T',.005)]:
        ci.show('E '+key,err[:,get(key)],bound if key=='Z' else None,bound if key!='Z' else None)
    ci.show('E_U - E_V',err[:,get('U')]-err[:,get('V')],-.02,.02)
    for key,other,limit in [('U','H',.4),('U','F',.4),('U','B',.85),('T','K',.25),('X','L',.75),('T','X',.1)]:
        ci.ratio('E '+key+'/'+other,E[:,get(key)],E[:,get(other)],hi=limit)
    ci.ratio('T/K fork',cur[:,get('T')],cur[:,get('K')],lo=1.1)
    r=methods['f']
    for key,lower,upper in [('F',None,.035),('H',.4,None),('X',.4,None),('T',None,.04)]:
        ci.ratio('f MSE '+key,r[:,get(key)],r[:,0],lower,upper)
    def contrast(u,compare=0):
        return u-u[:,compare:compare+1]
    y,pr,fixed=map(contrast,(w,forecast,w0))
    for label,arm,no,keep in [('other',slice(2,None),.015,.15),('R',1,.002,.10)]:
        yy=y[:,arm]
        residual=(pr[:,arm]-yy)**2
        ci.ratio('pred '+label+' / zero',residual,yy**2,hi=no)
        ci.ratio('pred '+label+' / keep',residual,(fixed[:,arm]-yy)**2,hi=keep)
    t=get('T')
    delta=contrast(w,1)[:,t]
    diff=contrast(forecast,1)[:,t]-delta
    ci.ratio('T-R pred vs N-R',diff**2,y[:,1]**2,hi=.0005)
    ci.ratio('T-R pred vs T-R',diff**2,delta**2)
    ci.tally()
    print('Arm, E at fork, E final, median final, worst, worse count, f,S,λ,c MSE to R normalized by N-R, RMS per input,recurrent,output, signed f change vs N, risk/ordinary, margin RMS vs R, switch vs R')
    md,sw,_=margin(w,w[:,1:2])
    for j,key in enumerate(names):
        sq=(w[:,j]-w[:,1])**2
        frac=E[:,j]/E[:,0]
        print(key,*[f'{u:.7g}' for u in [
             cur[:,j].sum()/cur[:,0].sum(),err[0,j],np.median(frac),frac.max(),(frac>1).sum(),
             *(methods[m][:,j].sum()/methods[m][:,0].sum() for m in ('f','S','l','cut')),
             *(np.sqrt(h.mean()) for h in (sq[:,:2],sq[:,2:6],sq[:,6:])),
             np.mean(geom['f'][:,-1,j]-geom['f'][:,-1,0]),post['error'][:,-1,j].sum()/post['error'][:,-1,0].sum(),np.sqrt(md[:,j].mean()),sw[:,j].mean()]])
    print('Distance to R relative to ordinary by age and arm',names)
    for k,step in enumerate([FORK,*POST]):
        v=energy(actual[:,k]).sum(0);print(step,np.round(v/v[0],7))
    print('Absolute forecast error for W, and per-arm MSE vs zero, persistence, leave-fold-out mean, fitted scalar and own fork vector')
    for j,key in enumerate(names):
        e=(pr[:,j]-y[:,j])**2
        if j==0:continue
        f=fixed[:,j];z=y[:,j];r=z-f
        small=cv(np.empty((n,0)),z)
        scalar=(f*z).sum(1);scale=(f*f).sum(1)
        t=(scalar.sum()-scalar)/(scale.sum()-scale)
        other=f+cv(f,r)
        print(key,*(f'{v:.7g}' for v in [np.sqrt(np.mean((w[:,j]-forecast[:,j])**2)),*[e.sum()/((z-v)**2).sum() for v in [0.,f,small,t[:,None]*f,other]]]))
    print('time, S N,R, RMS f N−R, risk N,R,T, RMS a,R,O,common N-R')
    for k,step in enumerate([FORK,*POST]):
        dw=actual[:,k,0]-actual[:,k,1]
        risk=np.pad(pre['error'][:,-1],((0,0),(0,1)),constant_values=np.nan) if k==0 else post['error'][:,k-1]
        print(step,*[f'{v:.7g}' for v in [*geom['S'][:,k,:2].mean(0),np.sqrt(np.mean((geom['f'][:,k,0]-geom['f'][:,k,1])**2)),*risk.mean(0)[[0,1,-1]],*[np.sqrt(np.mean(u*u)) for u in [dw[:,:2],dw[:,2:6],dw[:,6:],(dw[:,8:]+dw[:,6:8])/2]]]])
    print('T worst normalized starts',[(int(src['seeds'][i]),round(E[i,get('T')]/E[i,0],7)) for i in np.argsort(-E[:,get('T')]/E[:,0])[:5]])
    return E

if __name__=='__main__':evaluate(*read())
