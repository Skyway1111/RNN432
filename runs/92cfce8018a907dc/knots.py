from shapes import *
from pilot import run

def test(w,c,z):
    for i,knots in enumerate(([-1.,0.,1.],[-1.5,0.,1.5],[-2.,0.,2.],[-1.5,0.,1.,2.],[-2.,-1.,0.,1.,2.],[-2.,-.5,0.,.5,1.,1.5,2.,2.5],[-2.,0.,.75,1.5,2.5])):
        for k in [.5,.8]:
            yield f'k{i}/{k}',spline(w,c,z,knots,k)
if __name__=='__main__':
    run(512,32,test)
