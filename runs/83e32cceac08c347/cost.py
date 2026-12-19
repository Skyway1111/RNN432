"""CPU cost of the locked mechanisms. Run on all rows before filtering for changes."""
from time import process_time_ns
from natural import *


def timed(t,name,f,*args):
    at = process_time_ns()
    v = f(*args)
    t.setdefault(name,[]).append((process_time_ns()-at)/1e6)
    return v


def compact(v,stim,packed):
    a,r,o = weights(v.astype(float))
    o = center(o)
    x,_,_,mx,_ = stim
    h = prefix(x,a,r)
    sd = scales(h)[0]
    m,z,p = suffix(h,x,a,r,o)
    g,k = m>0,z>0
    L = gates(o,r,sd,g,k)[0]
    tau = max(.05,norm(L)*EPS*np.sqrt(.6)/np.pi)
    op = soft(p,r,o,sd,g,k,EPS,tau)
    u = np.zeros((len(LAG),5))
    u[LAG.index('M8')] = spectrum(mx@h/safe(sd))
    u[LAG.index('Q')] = spectrum(op)
    return apply(dict(b=u,a=None),'winner',packed),sd,op,tau


def score(v,stim,xx,cal,packed,t):
    a,r,o = weights(v.astype(float))
    x,eta = cal
    timed(t,'raw eigensystem',eigen,r)
    y,sd,op,tau = timed(t,'8192 two inputs or current smooth operator, 2048 calibration',compact,v,stim,packed)
    u,ang,Q = landmark(v,stim)
    np.testing.assert_allclose(y,apply(dict(b=u,a=None),'winner',packed),atol=1e-13)
    np.testing.assert_allclose(op,Q,atol=1e-13)
    def top():
        v = prefix(stim[0],a,r)
        return spectrum(stim[3]@v/safe(scales(v)[0]))
    timed(t,'8192 M8 alone, 2048',top)
    def simple():
        hc = prefix(stim[0],a,r)
        h9,h10,z = suffix(hc,stim[0],a,r,o)
        return spectrum(center(o)*scales(h10)[0])
    timed(t,'standardized O, 2048',simple)
    timed(t,'hidden pair blind rankings, 4096',lambda:np.argsort(eta@op.T,1))
    h = timed(t,'clean prefix, 4096',prefix,x,a,r)
    dh = eta*sd*EPS
    m,z,p = timed(t,'clean suffix, 4096',suffix,h,x,a,r,o)
    timed(t,'local two winners from clean gates, 4096',lambda:paired(p,linear(dh,r,o,m>0,z>0)))
    timed(t,'two exact hidden suffixes, 4096',perturbed,h,x,a,r,o,dh)
    u = timed(t,'two natural prefixes, 4096',prefix,xx,a,r)
    timed(t,'natural smooth score change, 4096',lambda:((u[:4096]-u[4096:])/safe(sd))@op.T)
    rule = timed(t,'two conditional rules, 4096 shared',roles9,xx)
    nodes = [(-np.sqrt(3.),1/6),(0.,2/3),(np.sqrt(3.),1/6)]
    for mode,quad in [('zero',[(0.,1.)]),('grid9',nodes),('roles9',rule)]:
        timed(t,mode+' two suffix laws, 4096',integrate,u,(a,r,o),tau,quad)


def main(dev,n):
    if dev:
        w = concat(True,8,'A1',['w'])['w'][:,:,-1].reshape(-1,432)
    else:
        w = read_archive(HERE,'start')['mid'].reshape(-1,432)
    t = {}
    stim = stimulus(1899971 if dev else CALIBRATION)
    xx = stimuli(dev)[0]
    cal = evaluation(dev)[0][:4096],noise(dev)[:4096]
    ref = read_archive(HERE,'ref')
    for i,v in enumerate(w[:n+1]):
        a = {} if i==0 else t
        packed = timed(a,'fit ridge once from 1280 archived profiles',fit,ref,'winner')
        score(v,stim,xx,cal,packed,a)
    print('Median and 10th/90th percentiles in CPU ms over',n,'models. Single thread, one warm-up.')
    for k,x in t.items():
        print(k,*np.quantile(x,[.5,.1,.9]).round(5))


if __name__=='__main__':
    main(sys.argv[1]=='dev',int(sys.argv[2]))
