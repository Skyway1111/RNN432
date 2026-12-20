"""Recompute a supplementary model using only the committed evidence and base weights."""
import outer
import pricing
from study import *


def run():
    a=np.load(ROOT/"pricing.npz")
    wset=next(pricing.rows())
    forecast=pricing.prepare(*wset)
    row=pricing.score_one(forecast,(5409300,0,0))
    keep=~np.isin(a["terms"],["fresh","packed","seconds_reuse","seconds_fresh","seconds_packed"])
    np.testing.assert_equal(row[keep],a["stats"][0,0,0,keep])
    print("Pricing panel first 80 contexts, all non-timing terms bitwise")
    z=np.load(ROOT/"outer.npz")
    b,j,s,w=next(outer.outer_models())
    for k,name in enumerate(outer.OUTER_NAMES):
        y,cost=outer.allplaces(w,name)
        np.testing.assert_equal(y,z["p"][0,0,0,k])
        np.testing.assert_equal(cost,z["cost"][0,0,0,k])
        print("Upper product",name,"prediction and work bitwise",y,cost)
    from az import panel
    g=rng(5409600+b,j,s)
    for half in (0,1):
        hits=0
        for _ in range(outer.N//2//32768):
            pred,true=panel.choices(w,g.standard_normal((32768,10)))
            hits+=(pred==true).sum()
        np.testing.assert_equal(hits,z["hits"][0,0,0,half])
    print("Upper product reference counts reproduced",outer.N,"decisions")


if __name__=="__main__":
    run()
