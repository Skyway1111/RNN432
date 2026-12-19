"""Only development cases; choose the site experiment before held acquisition."""
import numpy as np
from base import read
from surface import select


def report():
    out = []
    for i in range(-16,0):
        cut = read("cut",i)
        s = select(i,cut,read("pred",i))
        signed = s["site"]
        j = s["j"]
        w = cut["A"][0]
        o = w[272:].reshape(10,16)
        print(i,j,"timing",signed.sum(1)[-3:].round(3),"anal",round(s["part"].sum(),3),
              "j",s["part"][:,j].round(3),"alt",s["blind"].argmax(),s["count"].argmax(),
              "W",np.round([w[j],w[16+17*j],o[9,j]-o[:,j].mean()],3))
        out.append([signed.sum(),signed[-2:].sum(),signed[-2:,j].sum(),
                    s["part"].sum(),s["part"][:,j].sum(),*s["part"].sum(1)])
    print("means",np.array(out).mean(0).round(5))


if __name__=="__main__":
    report()
