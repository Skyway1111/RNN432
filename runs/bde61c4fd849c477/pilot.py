"""Throughput and numerical checks for the supplementary readouts."""
import time
from study import load,HERE,cost,digest
import revision,gauge

if __name__=="__main__":
    z=load(HERE/"data.npz")
    a=time.process_time()
    r=revision.panel(z,0,0,8192)
    b=time.process_time()
    print("posterior identities and redraw",r[0].shape,"one panel CPU",b-a,flush=True)
    q=gauge.run(z,0)
    print("gauge first control max match discrepancy",q["matches"].max(),"R",q["relyoke"],
          "CE",q["traince"],"final SHA256",digest(q["final"]),"CPU",time.process_time()-b,flush=True)
    cost()
