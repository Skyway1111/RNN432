"""Regenerate the final seven routes and independent native state from retained moments."""
from late import *

def verify():
    with np.load(HERE/'late.npz') as bundle:z=dict(bundle)
    c=Fork(GROUP,LATE)
    clock(c,CUT)
    for k in range(len(z['ids'])//GROUP):
        sl=slice(k*GROUP,(k+1)*GROUP)
        src=z['state'][sl]
        obs=c.run(src,0,5477775+k)
        w=obs.pop('w')
        for key,value in obs.items():
            np.testing.assert_array_equal(value,z[key][sl],err_msg=key)
        np.testing.assert_array_equal(w[:,-1,:2],z['end'][sl])
        for key,value in parts(w,z['j'][sl]).items():
            np.testing.assert_array_equal(value,z[key][sl],err_msg=key)
        native=Trainer(GROUP)
        clock(native,CUT)
        src0=src[:,:].copy()
        native.reset(src0,0,5477775+k)
        native.advance(END-CUT)
        np.testing.assert_array_equal(native.w[:,0].cpu().numpy(),w[:,-1,0])
        print('late seven branches and ordinary kernel all retained weights and summaries exact',k)
    usage()

if __name__=='__main__':verify()
