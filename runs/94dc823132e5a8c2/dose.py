"""Decompose the second-step momentum rescue into direction and length."""
import sys
from common import *
from report import Stats

def norm(a): return np.linalg.norm(a,axis=1,keepdims=True)

def run(count):
    from score import scores
    d=load(HOME/'carry_live.npz')
    out=[]; checks=[]; ratios=[]
    for i in range(count):
        w=d['firstw'][i]
        v,u=d['secondw'][i]-w
        length=norm(u)/norm(v)
        common=v/norm(v)
        fixed=(u*common).sum(1,keepdims=True)*common
        axis=stream(i,32768,33).standard_normal(432)
        raw=axis-(common@axis)[:,None]*common
        sham=fixed+norm(u-fixed)*raw/norm(raw)*np.array([[1.],[-1.]])
        steps=np.stack([v,u,u/length,v*length,sham])
        end=w+steps
        steps=end-w
        err=np.abs(np.stack([norm(steps[j])-norm(steps[k]) for j,k in ((0,2),(1,3),(1,4))]
                            +[norm(steps[4]-steps[0])-norm(steps[1]-steps[0])])).max()
        assert err<1.e-12,err
        x=stream(i,32768,29).standard_normal((4096,9))
        z=scores(end.reshape(-1,432),x)[0]
        out.append(z[::2]-z[1::2])
        checks.append(err); ratios.append(length)
    print('max matching error',max(checks))
    if count==len(d['ids']):
        store(HOME/'dose.npz',diff=np.stack(out),err=np.array(checks),ratios=np.stack(ratios))

def report():
    d=load(HOME/'dose.npz')
    z=d['diff']
    s=Stats(len(z),5499130)
    print('\nExploratory second-step controls. New 4096 prefixes j29 and paired Gaussian j33.')
    print('max step and sham distance error',d['err'].max(),'step length ratios 5,50,95%',np.quantile(d['ratios'],[.05,.5,.95]))
    for k,label in enumerate(('ordinary','m equal','direction only','length only','angle and length matched sham')):
        print(label,'G A and G lift vs ordinary',s.mean(z[:,k,0]),s.mean(z[:,k,1]),s.mean(z[:,k,0]-z[:,0,0]))
    print('direction only G lift / total',s.ratio(z[:,2,0]-z[:,0,0],z[:,1,0]-z[:,0,0]))

if __name__=='__main__':
    if sys.argv[1]=='report': report()
    else: run(int(sys.argv[1]))
