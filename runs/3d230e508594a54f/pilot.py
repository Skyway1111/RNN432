"""Engineering and dose checks only on reserved development starts."""
import sys
from pulse import *

def run(n):
    z = metadata(1959800,1960000)
    modes = ['both','both','both','v','m','layer','length','late','common']
    amplitudes = [12.,6.,24.]+[12.]*6
    rows = []
    if n==1:
        sel = np.flatnonzero(z['conflict'])[:1]
    else:
        # All sign conflicts, then evenly spaced non-conflicts.
        sel = np.r_[np.flatnonzero(z['conflict']),np.flatnonzero(~z['conflict'])[::3]][:n]
    z = take(z,sel)
    tiny._kernel()
    match()
    tick = time.process_time()
    jobs = [take(z,i) for i in range(len(sel))]
    results = stack(list(paired(lambda job: trial(job,modes,amplitudes),jobs)))
    print('n',len(jobs),'maximum step length error',results['norm_error'].max(),
          'CPU per', (time.process_time()-tick)/len(sel))
    for k,s in enumerate(amplitudes[:3]):
        f = forecast(z,s)
        y = supports(results['snaps'][:,-1,4*k:4*k+4])
        diff = (y==0) @ CONTRAST
        sub = z['conflict']
        print('amplitude',s,'conflict',sub.sum(),'Same-Cross average, aligned, opposed',
              diff.mean(),*[diff[sub&(z['aligned']==a)].mean() for a in [True,False]])
        for t in (768,1024,1536,2048,3072):
            pred = signed_inputs(f['pred'][:,:4,t//64-1])
            d = (pred==0)@CONTRAST
            ix = d!=0
            print('h',t,'n switch, pooled y, switch y, pos, neg, marked Y, mse, m-only, v-only',
                  ix.sum(), ((pred==y)).mean(),(pred[ix]==y[ix]).mean(),(d>0).sum(),(d<0).sum(),
                  (np.sign(d[ix])*diff[ix]).mean(), ((d-diff)**2).mean())
    print('all modes Same-Cross mean by conflict aligned and opposed')
    y = supports(results['snaps'][:,-1,:-1]).reshape(len(sel),-1,4)
    d = (y==0)@CONTRAST
    print('modes',modes)
    print(np.stack([d[sub&(z['aligned']==a)].mean(0) for a in [True,False]]))
    ref = np.sign((signed_inputs(forecast(z,12.)['pred'][:,:4,23])==0)@CONTRAST)
    print('signed marked',len(ref[ref!=0]),ref@d/max(1,np.count_nonzero(ref)))
    print('support agreement',np.mean(y==y[:,0:1],axis=(0,2)))
    print('strict native replay')
    x = tiny.train(z['start'][0], [int(z['seed'][0]),41], WARM)
    np.testing.assert_array_equal(x[TIMES[TIMES<=WARM],0],results['snaps'][0,:,-1])

if __name__=='__main__':
    run(int(sys.argv[1]))
