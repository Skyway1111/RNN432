from time import process_time
from control import *
if __name__=='__main__':
    for s in range(3):
        t=process_time()
        args=inputs(s,0,s,pilot=True)
        p,h=packed(*args)
        print('dev shape',s,len(p),h,'CPU',process_time()-t,flush=True)
        w,_,c,z=args
        m,d=fourth(w,c,z,.5,4)
        np.testing.assert_allclose(p['R28_all'][1],m,atol=1e-10)
        np.testing.assert_allclose(p['R28_all'][2],d,atol=1e-10)
