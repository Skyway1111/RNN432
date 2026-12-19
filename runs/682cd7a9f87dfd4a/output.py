"""Post-primary decomposition of label credit on the output weights, conditional on A."""
import sys
from scipy.special import ndtr

from spec import *

# The first three paths must replay the original experiment.
LABELS = ('U','V','A+read','V+read','J','K','scaledK','rotate','site','rest')
ARMS_OUT = ('U','V','A+read','V')+('A+read',)*6
BASE = ('N','A')
OUT = BASE+LABELS
OLD = 'q[b][17+k][i]=(val+at(mode==7&&A?sign*v:0.f,k))*h[9];'
NEW = """
        int branch=m%variants;
        float full=at(A?v:0.f,k);
        float mean=k<8?.125f:0.f;
        float J=alpha*((k==9)-mean);
        float K=alpha*(mean-(k==c));
        float rotated=alpha*((k==9)-(k==(c+1)%8));
        float correction=branch<2?0.f:branch<4?full:
             branch==4?J:branch==5?K:branch==6?1.133893419f*K:branch==7?rotated:
             ((branch==8)==(i==j)?full:0.f);
        q[b][17+k][i]=(val-(A?correction:0.f))*h[9];
"""


def source():
    code = (HERE/'grad.cu').read_text()
    assert code.count(OLD)==1 and len(ARMS_OUT)==len(LABELS)==10
    return code.replace(OLD,NEW)


def adjoints(w,x,j):
    x = x.astype(float)
    m = x[:,:8].argmax(1)
    top = x[:,:8].max(1)
    x9,x10 = x[:,8:].T
    p,q = ndtr(-x10),ndtr(top)
    alpha = np.where(x9>x10,q,np.where(x9<top,-p,0))/(p+q)*(x10>top)
    eye = np.eye(10)
    u = eye[:8].mean(0)
    J = alpha[:,None]*(eye[9]-u)
    K = alpha[:,None]*(u-eye[m])
    R = alpha[:,None]*(eye[9]-eye[(m+1)%8])
    full = J+K
    def energy(v):
        return np.sum(v*v,axis=1)
    np.testing.assert_allclose((J*K).sum(1),0.,atol=1e-15)
    np.testing.assert_allclose(energy(J),energy(K)*9/7,atol=1e-15)
    np.testing.assert_allclose(energy(R),energy(full),atol=1e-15)
    h = cond(w,x)
    def output(v):
        return v.T@h/len(x)
    f = output(full)
    cell = f*(np.arange(16)==j)
    zero = np.zeros_like(f)
    return np.stack((f,zero,f,f,output(J),output(K),output(K)*np.sqrt(9/7),output(R),cell,f-cell))


def smoke():
    source()
    rng = np.random.default_rng(DEV+2890)
    for j in range(16):
        z = adjoints(rng.normal(size=432)/6,rng.normal(size=(1024,10)),j)
        np.testing.assert_allclose(z[2],z[4]+z[5],atol=1e-15)
        np.testing.assert_array_equal(z[2],z[8]+z[9])
    print('output energy, orthogonality, additivity and site masks checked')


def gpu(start,count):
    from time import monotonic
    from train import Trainer,gradient,resources,setup,th
    from acquire import GROUP,BLOCK,load,record
    setup()
    kernel = th.cuda._compile_kernel(source(),'gradient')
    tr = Trainer(kernel,GROUP,ARMS_OUT)
    assert start%BLOCK==0 and (not count or count%BLOCK==0)
    for i in range(start,start+max(1,count),BLOCK):
        tic = monotonic()
        if count:
            ws,sites = load('pre',i)['state'][:,0],load('forecast',i)['sites']
            ref = load('active',i)
            seed = FIRST+i+4000
        else:
            ref = load('dev',0)
            ws,sites,seed = ref['cut'],ref['sites'],DEV+1400
        blocks = []
        for b in range(0,len(ws),GROUP):
            ix = slice(b,b+GROUP)
            tr.start(ws[ix],CUT,seed+b,sites[ix])
            if not count or not b:
                x = th.randn(GROUP,1024,10,device='cuda')
                g,_ = gradient(kernel,x,tr.w.detach(),tr.ids,len(LABELS))
                raw = g.cpu().numpy().reshape(GROUP,len(LABELS),432)
                d = raw[:,1:2,272:]-raw[:,:,272:]
                expected = np.stack([adjoints(w,t,j) for w,t,j in
                                     zip(ws[ix,0],x.cpu().numpy(),sites[ix,0])])
                err = np.linalg.norm((d.reshape(expected.shape)-expected).reshape(GROUP,-1),axis=1)
                norm = np.linalg.norm(expected.reshape(GROUP,-1),axis=1)
                print('first output edit vs FP64 max abs,norm-relative',abs(d.reshape(expected.shape)-expected).max(),(err/norm).max())
                assert (err/norm).max()<1e-4
                np.testing.assert_array_equal(raw[:,1:,:272],np.repeat(raw[:,1:2,:272],len(LABELS)-1,axis=1))
                tr.start(ws[ix],CUT,seed+b,sites[ix])
            values = tr.run(ACTIVE)
            for key,val in values.items():
                if key=='x':
                    np.testing.assert_array_equal(val,ref[key][ix])
                else:
                    np.testing.assert_array_equal(val[:,:3],ref[key][ix][:,[ARMS.index(n) for n in LABELS[:3]]])
            blocks.append(values['w'][:,3:])
        if count:
            record('output',i,dict(w=np.concatenate(blocks)))
        print('exact U,V,A+read W, m, v, inputs and logs; output decomposition',len(ws),'seconds',monotonic()-tic)
    resources()


def pack(n):
    from blocks import cat,diagonal
    from score import Panel,evaluate
    sites = np.load(HERE/'cut.npz')['sites'][:n]
    obs = np.load(HERE/'active.npz')
    new = cat('output',n)['w']
    w = np.concatenate((obs['w'][:n,[ARMS.index(k) for k in OUT[:5]]],new[:,:,-1]),axis=1)
    history = np.concatenate((obs['history'][:n,[ARMS.index(k) for k in OUT[:5]]],diagonal(new,sites)),axis=1)
    scores,_ = evaluate(w,sites,Panel(),OUT)
    np.testing.assert_array_equal(scores[:,:5],obs['scores'][:n,[ARMS.index(k) for k in OUT[:5]]])
    assert np.isfinite(scores).all()
    np.savez_compressed(HERE/'output.npz',w=w,history=history,scores=scores)
    print('output archive',n,digest(w,history,scores))


def summary():
    from report import Table,Draws
    z = dict(np.load(HERE/'output.npz'))
    n = len(z['w'])
    t = Table(z,OUT,Draws(n))
    print('\nPost-primary output-only pathways. Reuses primary future, starts',FIRST,'to',FIRST+n-1)
    t.means('A output')
    t.trajectory(ACTIVE)
    print('arm first observed beta>.75 at respective snapshot, final column never')
    for ix,k in enumerate(OUT):
        hit = z['history'][:,ix]>.75
        first = np.argmax(np.column_stack((hit,np.ones(n))),axis=1)
        print(k,*np.bincount(first,minlength=len(ACTIVE)+1))
    for field in ['accH','b','openH','e','accS','joint','acc','CE','accAL','toMH','to9H']:
        y = t.field(field)
        req = {('accH','J','scaledK'):.25,('accH','rest','site'):.15,
               ('accH','rotate','A+read'):-.1,('acc','A+read','rotate'):0.,
               ('b','V+read','A+read'):.1}
        for a,b in [('J','scaledK'),('J','K'),('J','A'),('A+read','J'),('rest','site'),
                    ('A+read','rest'),('site','A'),('rotate','A+read'),('V+read','A+read'),('N','V+read')]:
            if field=='acc' and a=='rotate':
                a,b = b,a
            t.trial(f'{field} {a} minus {b}',y[a]-y[b],req.get((field,a,b)),field=='acc')
        t.trial(field+' direct x read',y['V+read']-y['A+read']-y['V']+y['A'],0. if field=='accH' else None,True)


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='smoke':
        smoke()
    elif mode=='gpu':
        gpu(*map(int,sys.argv[2:4]))
    elif mode=='pack':
        pack(int(sys.argv[2]))
    else:
        assert mode=='report'
        summary()
