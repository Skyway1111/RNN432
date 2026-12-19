"""Reconstruct the development comparison, separate from all held seeds."""
import numpy as np
from pulse import AGES, pilot,read,save
from design import prepare
from trials import train
from calibrate import calibration
import coupled, curve

if __name__ == '__main__':
    for i in range(-1,-13,-1):
        pilot(i)
        for age in AGES:
            b = prepare(read('pilot',i,age),i,age)
            arms = ('FP','FQ','FX','HP','HX','Fsmall','Fbig','FA','FN','FB','FW','Fcut','Fsham')
            save('dev',i,age,train(i,age,b,subset=arms))
    for age in AGES:
        print(age,*calibration(age))
        for model in (curve,coupled):
            z = np.stack([model.dev(i,age) for i in range(-1,-13,-1)])
            y = z[:,:1]
            print(model.__name__, 'NMSE',((z-y)**2).sum((0,2))/(y**2).sum((0,2)))
            print('means',z[:,:,-1].mean(0))
