"""Pre-registration diagnostics for the separate anchored control."""
import numpy as np
from develop import load,mse
from tangent import OBJECTIVES, CURVES


def report():
    A, = load("anchor","anchor")
    M, S, OK = load("tangent","tangent scalar valid")
    B, = load("pred","L")
    print("means",S.mean(0),"valid",OK.sum(0))
    for j in range(2):
        for k,name in enumerate(OBJECTIVES):
            v = A[:,j,k]
            print("dose",j,name,"H",mse(v-B[:,0]),"zero",mse(v),"local",mse(v-M[:,k%3]))
        for q in (0,2,4,6):
            print(j,CURVES[q],"MSE/zero",mse(A[:,j,:2]-M[:,q:q+2])/mse(A[:,j,:2]),
                  "D MSE/zero",mse(A[:,j,1]-A[:,j,0]-M[:,q+1]+M[:,q])/mse(A[:,j,1]-A[:,j,0]))
    print("true small vs local",np.stack([S[:,7]-S[:,6], S[:,1]-S[:,0],S[:,3]-S[:,2]]).round(3))


if __name__=="__main__":
    report()

if __name__=="__main__":
    A,H,C = load("anchor","anchor anchorPairs modalPairs")
    M,E = load("tangent","proj eig")
    L, = load("score","L")
    B, = load("pred","L")
    for j in range(3):
        x = A[:,j,:2] if j<2 else L[:,[0,1],[0,1]]
        print("mode",j,"H",round(mse(x-B[:,None,0]),5))
        for k in (0,2,4):
            r = M[:,k:k+2]
            print(k,"square",round(mse(x-r),6),"D",round(mse(x[:,1]-x[:,0]-r[:,1]+r[:,0])/mse(x[:,1]-x[:,0]),4),
                  "swap",round(mse(x-r)/mse(x-r[:,::-1]),4))
        if j<2:
            for name,z in [("H",H[:,j,:2]),("modal",C[:,j])]:
                c=z.sum((0,1,2))
                print(name,2*c[0]/sum(c[1:3]))
    print("range",E.min(),E.max())
