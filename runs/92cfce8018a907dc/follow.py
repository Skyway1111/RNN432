import summarize as sm
from summarize import *
from gates import LABELS
from scalar import LENGTH


def gate_report():
    data=load('gates')
    def calc(x):
        out={}
        for mode in ('A','R28'):
            for k in ('raw','within'):
                key=mode+'_'+k
                out[key]=x[key]
                for group in LABELS:
                    out[key+'_'+group]=x[key+'_'+group]/x[key]
        out['R28/A within']=x['R28_within']/x['A_within']
        for g in LABELS:
            out['gain_'+g]=(x['A_within_'+g]-x['R28_within_'+g])/(x['A_within']-x['R28_within'])
        return out
    m={k:means(v) for k,v in data.items()}
    band('Gates at leader, fourth, fifth and remaining lower slots. Shapley shares of loss',
         calc({k:v[1:] for k,v in m.items()}),calc({k:bootstrap(v) for k,v in data.items()}))
    print('Diagnostic by anchor. Bits changed, effect of unfreezing given group first and last, absolute within-variance units.')
    for mode in ('A','R28'):
        for s in (1,2):
            for g in LABELS:
                print(f'{mode:4s} {SCALES[s]:.3f} {g:8s}',*(f'{m[mode+"_"+k+g][s]:+.7f}' for k in ['flips_','within_alone_','within_last_']))


def scalar_report():
    t=load('scalar')
    def calc(x):
        out={k:v for k,v in x.items() if k.startswith('mse_')}
        out['A minus phi1']=x['mse_A']-x['mse_phi1.0']
        out['A minus softmax']=x['mse_A']-x['mse_softmax']
        out['A/phi1 x build']=x['mse_A']/x['mse_phi1.0']*5680/2930
        out['A vs iid model']=x['mse_A']/x['V']*5680/2880
        out['phi1 vs iid model']=x['mse_phi1.0']/x['V']*2930/2880
        out['screen']=x['screen']
        out['verify']=x['verify']
        out['negweight']=x['negweight']
        out['grossweight']=x['grossweight']
        return out
    m={k:means(v) for k,v in t.items()}
    band('Cheap anchor-only probability baselines and selected reversals',
         calc({k:v[1:] for k,v in m.items()}),calc({k:bootstrap(v) for k,v in t.items()}))
    print('Standalone conditional signed biases, by noise, 0 .002 .004')
    for k,v in m.items():
        if k.startswith('bias_'):
            print(k,*v)
    print('Anchor ties, flat counts over 390*1024',np.nansum(t['ties']),np.nansum(t['flat']))
    # For disjoint pairs Z=(Yi-Yj)(Hi-Hj)/2 is in [-.5,.5], Hoeffding covers all 390.
    h=np.sqrt(np.log(390/.05)/LENGTH)
    print('Selected worst of 1024 by screen covariance per model. One-sided 95% familywise Hoeffding half-width',h)
    for s in (0,1,2):
        a=t['verify'][:,:,s]
        z=a[np.isfinite(a)]
        print(f'{SCALES[s]:.3f} independent cov<0 {np.sum(z<0)}/{len(z)}, upper<0 {np.sum(z< -h)}/{len(z)}, range {z.min():.7f}..{z.max():.7f}')
    print('Counts over all 390',np.sum(t['verify']<0),np.sum(t['verify']< -h))
    print('First noisy direction per base and scale. b j s screen row, screen covariance, validation covariance, accuracy and m')
    for b in range(6):
        for s in (1,2):
            print(b,0,s,int(t['selected'][b,0,s]),*(f'{t[k][b,0,s]:.6f}' for k in ('screen','verify','actual','pred')))


def bound_report():
    data,names=load('moments')
    a=data['within'][...,0]
    b=data['total'][...,0]
    def transform(v,t):
        return {'between/total':1.-v/t,'1anchor + 1hit':2*(1.-v/t),'A exact mean floor':(1+ADJ/FWD)*(1.-v/t)}
    band('Lower bounds with zero residual variance and one new iid context per anchor',
         transform(means(a)[1:],means(b)[1:]),transform(bootstrap(a),bootstrap(b)))
    print('Per base optimistic ratio for setup exactly one forward and one hit, no overhead')
    for base,y in zip(BASES,2*(1.-bybase(a)/bybase(b))):
        print(base,*y)


if __name__=='__main__':
    sm.ROOT=DIR/sys.argv[1]
    gate_report()
    scalar_report()
    bound_report()
