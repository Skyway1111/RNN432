"""Float64 held-panel decisions. Match every arm to the ordinary sibling at the same age."""
from time import monotonic
import sys
import torch as t
from panel import panel
from spec import *

QM = ('Y','pair','high','low','q_gain','q_loss','q_change','D_only','T_only',
      'pair_fix','out_fix','last_fix','p_fail','out_fail','last_fail',
      'mean_dD','mean_dT','mean_dM','near_dD','near_dT','near_dM','D_rises',
      'rescue_Dpos','loss_Dpos','rescue_Dneg','loss_Dneg')
IM = ('acc','H','I','L','change','wrong','gain','loss','ce','Hmax','Hthird',
      'wrong_max','wrong_third','wrong_other','toLast','fromLast',
      'loss_max','loss_third','loss_other','gain_max','gain_third','gain_other',
      'shareH','shareI','shareL')
METRICS = QM+IM

def arr(y):
    return t.as_tensor(y,device='cuda')

def forward(w,x):
    g,b = w.shape[:2]
    flat = w.reshape(-1,432)
    a = flat[:,None,:16]
    r = flat[:,16:272].reshape(-1,16,16)
    h = (a*x[None,:,0,None]).relu_()
    for k in range(1,10):
        h = t.bmm(h,r.mT).addcmul_(a,x[None,:,k,None]).relu_()
    return h.reshape(g,b,-1,16)

def logits(h,o):
    g,b = h.shape[:2]
    z = t.bmm(h.reshape(g*b,-1,16),o.reshape(g*b,10,16).mT)
    return z.reshape(g,b,-1,10)

def average(x):
    return x.mean(-1,dtype=t.float64)

def quartet(z,y,sigma):
    g,b = z.shape[:2]
    z = z.reshape(g,b,-1,4,10)
    yy = y[None,None,:,:,None].expand(g,b,-1,-1,-1)
    alt = yy[:,:,:,[1,0,3,2]]
    true = z.gather(-1,yy).squeeze(-1)
    pair = true-z.gather(-1,alt).squeeze(-1)
    # Mask in place in this private score buffer.
    z.scatter_(-1,yy,-t.inf)
    z.scatter_(-1,alt,-t.inf)
    outside = 2*(true-z.amax(-1))
    last = 2*(true-z[...,9])
    dp = pair.amin(-1)
    dq = outside.amin(-1)
    margin = t.minimum(dp,dq)
    success = margin>0
    base = success[:,:1]
    gain = success&~base
    loss = base&~success
    dist = pair.mean(-1)
    d0 = dist[:,:1]
    # For diagnostics only, tolerance removes cancellation near exact zero.
    pos = d0>1e-12
    m0 = margin[:,:1]
    dd,dm = dist-d0,margin-m0
    dt = dd-dm
    near = (-.5*(m0/sigma).square()).softmax(-1)
    pairbind = dp<=dq
    lastbind = (~pairbind)&(last.amin(-1)==dq)
    vals = [success,dp>0,(t.minimum(pair,outside)[...,0::2]>0).all(-1),
            (t.minimum(pair,outside)[...,1::2]>0).all(-1),gain,loss,success!=base,
            m0+dd>0,margin-dd>0,gain&pairbind[:,:1],gain&~pairbind[:,:1],gain&lastbind[:,:1],
            ~success&pairbind,~success&~pairbind,~success&lastbind,
            dd/sigma,dt/sigma,dm/sigma]
    out = [average(v) for v in vals]
    out.extend([(near*v).sum(-1)/sigma for v in (dd,dt,dm)])
    out.extend(average(v) for v in (dd>1e-12,gain&pos,loss&pos,gain&~pos,loss&~pos))
    assert len(out)==len(QM)
    return out

def ordinary(z,order):
    g,b = z.shape[:2]
    top,y,third = (order[None,None,:,i] for i in [-1,-2,-3])
    target = y[:,:,:,None].expand(g,b,-1,-1)
    v = z.gather(-1,target).squeeze(-1)
    ce = z.logsumexp(-1)-v
    pred = z.argmax(-1)
    ref = pred[:,:1]
    correct = pred==y
    prev = correct[:,:1]
    changed = pred!=ref
    wrong = changed&~correct&~prev
    gain,loss = correct&~prev,~correct&prev
    high,mid = top==9,y==9
    low = ~(high|mid)
    def cond(x,m):
        return average(x&m)/average(m).clamp_min(1e-30)
    def to(x,z):
        return [average(x&(z==top)),average(x&(z==third)),average(x&(z!=top)&(z!=third))]
    out = [average(correct),*(cond(correct,m) for m in (high,mid,low)),
           *(average(v) for v in (changed,wrong,gain,loss,ce)),
           cond(pred==top,high),cond(pred==third,high),
           *to(wrong,pred),average(changed&(pred==9)),average(changed&(ref==9)),
           *to(loss,pred),*to(gain,ref),
           *(average(m).expand(g,b) for m in (high,mid,low))]
    assert len(out)==len(IM)
    return out

class Test:
    def __init__(self,seed,nq=NQ,ni=NI):
        q,y,x = panel(seed,nq,ni)
        self.x = arr(np.concatenate([q.reshape(-1,10),x]))
        self.y = arr(y)
        self.order = arr(x.argsort(1))
        self.nq = nq
        self.ni = ni

    def measure(self,h,o,sigma):
        z = logits(h,o)
        m = self.nq*4
        return t.stack(quartet(z[:,:,:m],self.y,sigma)+ordinary(z[:,:,m:],self.order),-1)

    def score(self,w,sigma,chunk=2):
        def block(rows):
            return self.measure(forward(rows,self.x),rows[:,:,272:],sigma)
        return t.cat([block(v) for v in w.split(chunk)])

def vet(x):
    ix = {k:x[...,j] for j,k in enumerate(METRICS)}
    assert np.isfinite(x).all()
    def same(a,b):
        np.testing.assert_allclose(a,b,rtol=0,atol=5e-10)
    for v,a,b in [('Y','q_gain','q_loss'),('acc','gain','loss')]:
        same(ix[v]-ix[v][:,:1],ix[a]-ix[b])
    same(ix['Y']+ix['p_fail']+ix['out_fail'],1.)
    same(ix['q_gain'],ix['pair_fix']+ix['out_fix'])
    same(ix['change'],ix['wrong']+ix['gain']+ix['loss'])
    for tag in ('wrong','gain','loss'):
        same(ix[tag],sum(ix[tag+'_'+k] for k in ('max','third','other')))
    same(ix['acc'],sum(ix[v]*ix['share'+v] for v in 'HIL'))
    # Open-loop gradient replacements can produce extremely large late scores.
    np.testing.assert_allclose(ix['near_dD']-ix['near_dT'],ix['near_dM'],atol=5e-10,rtol=2e-13)
    same(ix['q_gain'],ix['rescue_Dpos']+ix['rescue_Dneg'])
    same(ix['q_loss'],ix['loss_Dpos']+ix['loss_Dneg'])

def score(age,j,rep=0,pilot=False):
    tic = monotonic()
    obs = read(file('dev',4,age) if pilot else file('live',j,age,rep))
    ds = read(file('devdesign',4,age) if pilot else file('design',j,age))
    rows = []
    weights = arr(obs['w']).double()
    base = DEV+600 if pilot else START+4000+rep*1000+GROUP*j
    for i,w in enumerate(weights):
        panel = Test(base+i)
        v = panel.score(w,ds['stats'][i,0]).cpu().numpy()
        vet(v)
        rows.append(v)
    data = np.stack(rows)
    if pilot:
        print('dev score',age,'n',len(data),'time',monotonic()-tic)
    else:
        store(file('test',j,age,rep),scores=data)
        print('score time',age,j,rep,monotonic()-tic)
    return data

if __name__=='__main__':
    from train import resources
    t.cuda.set_per_process_memory_fraction(.3)
    if sys.argv[1]=='pilot':
        for age in AGES:
            score(age,0,pilot=True)
    else:
        for age in map(int,sys.argv[2:]):
            for j in range(COUNT//GROUP):
                score(age,j,int(sys.argv[1]))
    resources()
