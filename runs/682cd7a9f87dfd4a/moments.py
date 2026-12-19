"""Independent future. Separate the first and second Adam inputs on one physical coordinate."""
import sys
from time import monotonic

from acquire import BLOCK,GROUP,load,record
from train import Trainer,initial,resources,setup,th
from spec import *

EDITS = ('U','V','CEh')
EXTRA = tuple(k for arm in EDITS for k in (arm,arm))+('N','A')
NAMES = tuple(arm+moment for arm in EDITS for moment in ('_m','_v'))+('Upeer','Vpeer')
U = REPEAT.index('U')
assert REPEAT[U:U+2]==('U','V')
TRACK = 'inherit raw edited dA dH Hce Sce decay'.split()


class Moments(Trainer):
    def __init__(self,kernel,n):
        arms = REPEAT+EXTRA
        self.modes = th.tensor(([0]*len(REPEAT)+[1,2]*3+[0,0])*n,device='cuda')[:,None]
        self.history = th.zeros((n*len(arms),7),device='cuda',dtype=th.float64)
        self.totals = th.zeros((n*len(arms),8),device='cuda',dtype=th.float64)
        super().__init__(kernel,n,arms)

    def modify(self,opt,args,kw):
        state = opt.state.get(self.w)
        if not state:
            return
        m = state['exp_avg']
        idx = self.sites
        g = self.w.grad.gather(1,idx)
        base = g+self.delta
        by_arm = self.delta.view(self.n,-1)
        by_arm[:,-2:].copy_(by_arm[:,U:U+2].roll(-1,0))
        g.view(self.n,-1)[:,-2:].sub_(by_arm[:,-2:])
        # To update v with gv and m with gm, initialize m at m + (gm-gv)/9.
        gv = th.where(self.modes==1,base,g)
        gm = th.where(self.modes==2,base,g)
        self.w.grad.scatter_(1,idx,gv)
        m.scatter_(1,idx,m.gather(1,idx)+(gm-gv)/9)
        inputs = th.cat((th.zeros_like(base),base,gm,self.terms[:,1:]),1)
        self.history.mul_(.9).add_(inputs,alpha=.1)
        self.totals[:,7:].add_(self.w.detach().gather(1,idx)*self.lr,alpha=.001)

    def step(self):
        if not hasattr(self,'hook'):
            self.hook = self.opt.register_step_pre_hook(self.modify)
        super().step()
        st = self.opt.state[self.w]
        v = st['exp_avg_sq'].gather(1,self.sites).double()
        step = self.t.double()
        scale = self.lr/(1-.9**step)/((v/(1-.999**step)).sqrt()+1e-8)
        self.totals[:,:7].add_(self.history*scale)

    def start(self,state,t,seed,sites):
        super().start(state,t,seed,sites)
        self.history.zero_()
        self.totals.zero_()
        st = self.opt.state[self.w]
        self.history[:,:1].copy_(st['exp_avg'].gather(1,self.sites))

    def trace(self):
        return self.totals.view(self.n,len(self.arms),len(TRACK)).cpu().numpy()


def rows(tr,state,sites,seed,grid=ACTIVE):
    tr.start(state,CUT,seed,sites)
    out = tr.run(grid)
    logs = out['log']
    np.testing.assert_array_equal(logs[:,-2:,:,4:7],np.roll(logs[:,U:U+2,:,4:7],-1,0))
    credit = tr.trace()
    idx = tr.sites.view(tr.n,-1).cpu().numpy()
    actual = np.take_along_axis(state[:,0],idx,1)-np.take_along_axis(out['state'][:,:,0],idx[...,None],2)[...,0]
    err = np.abs(actual-credit[:,:,[0,2,7]].sum(2))
    assert np.isfinite(credit).all() and np.isfinite(err).all()
    for row,arm in zip(*np.where(err>=.002)):
        name = (REPEAT+NAMES)[arm]
        scale = 1+abs(actual[row,arm])
        print("absolute sum check MISS",seed-8000+row,name,"change",actual[row,arm],
              "history",credit[row,arm],"error",err[row,arm],"scaled",err[row,arm]/scale)
        assert name in ("other","Upeer","Vpeer") and err[row,arm]/scale<.0002
    extras = dict(w=out['w'][:,len(REPEAT):,-1],log=out['log'][:,len(REPEAT):,-1],credit=credit,err=err)
    live = {k:(v if k=='x' else v[:,:len(REPEAT)]) for k,v in out.items()}
    return live,extras


def pilot(kernel):
    data = load('dev',0)
    state,sites = data['cut'],data['sites']
    tr = Moments(kernel,GROUP)
    seed = DEV+2800
    tr.start(state,CUT,seed,sites)
    tr.advance(1)
    s = tr.state()
    j = 16+17*sites[:,0]
    sel = np.arange(len(sites))
    for z,name in enumerate(EDITS):
        original = REPEAT.index('A' if name=='V' else 'N')
        edited = REPEAT.index(name)
        for k in (0,1):
            position = len(REPEAT)+2*z+k
            # Expected moments from the same first gradients updated in the two references.
            expected = s[:,original].copy()
            expected[sel,k+1,j] = s[sel,edited,k+1,j]
            m = expected[sel,1,j].astype(float)
            v = expected[sel,2,j].astype(float)
            w = state[sel,0,j].astype(float)
            desired = w-LR[CUT]*(.001*w+m/(1-.9**(CUT+1))/(np.sqrt(v/(1-.999**(CUT+1)))+1e-8))
            expected[sel,0,j] = desired
            diff = abs(expected-s[:,position])
            print('first step errors',name,k,diff.max((0,2)))
            assert diff.max()<1e-5
            diff[sel,:,j] = 0
            assert not diff.any()
    other = Trainer(kernel,GROUP,REPEAT)
    other.start(state,CUT,seed,sites)
    ref = other.run(ACTIVE)
    start = monotonic()
    live,extra = rows(tr,state,sites,seed)
    print('moment dev us per model-step',(monotonic()-start)*1e6/tr.b/(STOP-CUT))
    for key,vals in live.items():
        np.testing.assert_array_equal(vals,ref[key])
    print('all 12 ordinary-design trajectories exact relative to untouched REPEAT',digest(*live.values()))
    print('max Adam signed sum error',extra['err'].max())
    k = REPEAT.index('other')
    wrong = state[sel,0,j]-live['state'][sel,k,0,j]-extra['credit'][:,k][:,[0,2,7]].sum(1)
    print('other control max erroneous residual from using j instead of runner-up',abs(wrong).max())
    assert abs(wrong).max()>1.


def run(kernel,start,count,replay):
    tr = Moments(kernel,GROUP)
    assert start%BLOCK==0 and count>0 and count%GROUP==0
    for i in range(start,start+count,BLOCK):
        t = monotonic()
        state = load('pre',i)['state'][:,0]
        sites = load('forecast',i)['sites']
        pieces = []
        for a in range(0,min(BLOCK,start+count-i),GROUP):
            pieces.append(rows(tr,state[a:a+GROUP],sites[a:a+GROUP],FIRST+i+a+8000))
        for name,parts in zip(('repeat','moments'),zip(*pieces)):
            out = {k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
            record(name,i,out,replay)
        print('block seconds',round(monotonic()-t,3))


def cpu():
    rng = np.random.default_rng(DEV+2801)
    m,g,d = rng.normal(size=(3,128))
    for gm,gv in [(g-d,g),(g,g-d)]:
        np.testing.assert_allclose(.9*(m+(gm-gv)/9)+.1*gv,.9*m+.1*gm,atol=1e-15)
    assert len(NAMES)==8 and len(TRACK)==8
    print('Adam input adjustment and shape checks passed')


if __name__=='__main__':
    if sys.argv[1]=='cpu':
        cpu()
        raise SystemExit
    kernel = setup()
    if sys.argv[1]=='pilot':
        pilot(kernel)
    else:
        run(kernel,*map(int,sys.argv[1:3]),len(sys.argv)>3)
    resources()
