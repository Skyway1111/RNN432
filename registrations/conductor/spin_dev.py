from spin import *
def read_spin(group):
    data=[dict(np.load(rot/f'spin-{s}.npz')) for s in group]
    return {k:np.stack([v[k] for v in data]) for k in data[0]}
def baseline(v,c,b):
    w=field.unpack(v,16,10)
    a,r,o=w
    j=np.arange(9,-1,-1)
    # Output from an unsaturated mode and uniform gate impulse
    z,i,M=projections(r)
    raw=np.zeros(10)
    if i is not None:
        phase=2*((c@o)@M@a)/z[i]
        raw=(np.exp(1j*np.angle(z[i])*j)*phase).real
    C=deterministic(w,np.full((10,1,16),.5))
    return np.stack([C@o.T@c,raw])
def control(s,v):
    b,c,tr=target(s)
    z=np.stack([[baseline(w,c,b) for w in row] for row in v])
    # Time-translation template rotates one clock tick per delay at fixed gates
    j=np.arange(9,-1,-1)
    k=np.arange(2,5)
    phase=(b[1:4]*np.exp(-1j*k[:,None]*j*turn)).mean(1)
    sign=np.array([0,-1,1,0,0,0,0,-.5,.5,0,0])
    clock=np.real(phase[:,None,None]*np.exp(1j*(k[:,None,None]+sign[None,:,None])*j*turn))
    return np.concatenate([z,clock[:,:,None,:],np.broadcast_to(b[1:4,None,None],clock[:,:,None].shape)],axis=2)
def direction(x,i):
    diff=x[:,:,i]-x[:,:,i+1]
    k=np.arange(1,4)
    return (diff[:,k-1,k-1]-diff[:,k-1,k+1])*.5
def hits(win,x,group):
    y=x.argsort(1)[:,-2]
    scores=[]
    for s,row in zip(group,win):
        b=target(s)[0][:5]
        scores.append(np.stack([(gate[row]==gate[y]).mean(-1) for gate in b],axis=-1))
    return np.stack(scores)
def study(group):
    x=panelset(866641)[:2048]
    q=read_spin(group)
    base=np.stack([control(s,u) for s,u in zip(group,q['v'])])
    methods=('degree2','linear','half','eigen','clock','teacher')
    f=np.concatenate([q['score'],base],axis=3)
    print('pred',f.shape,'actual',q['z'].shape,'diag',q['diagnostic'].mean((0,1)))
    for i in (1,3,5,7,9):
        for j in range(3):
            act=partition_score(q['z'][:,:,i:i+2,j])
            pred=partition_score(f[:,:,i:i+2])
            u=(act[...,None,:]==pred)
            print(arms[i],j,'partition hit',u.mean((0,1,2,4)).round(3),'complete',u.all(-1).mean((0,1,2)).round(3))
        print('hidden',direction(q['rho'],i).mean())
    print('old grouping', (partition_score(q['z'][:,:,0,0])==base[:,:,0,-1]).mean())
    for h in [0,1]:
        print('hidden error',h,np.sqrt(np.mean((q['hidden'][:,:,:,h]-q['rho'])**2)))
    stats=hits(q['choices'],x,group)
    for j in range(3):
        for t in range(3):
            v=stats[:,j,:,:,t]
            print('stream',j,'step',stages[t],'direction',np.round([direction(v,i).mean() for i in [1,3,5,7,9]],4))
    for t in range(3):
        a,r,p=q['choices'][:,:,:,:,t].transpose(1,0,2,3,4)
        for i in [1,3,5,7]:
            odd=a[:,:,i]!=a[:,:,i+1]
            print('exact',stages[t],arms[i],'change',odd.mean(),'pred',np.mean(p[:,:,i:i+2]==a[:,:,i:i+2]),'repeat',np.mean(r[:,:,i:i+2]==a[:,:,i:i+2]),
                 'joint recalled',[np.mean((m[:,:,i:i+2]==a[:,:,i:i+2]).all(2)[odd]) for m in (p,r)])
    return stats
if __name__=='__main__':study(dev)
