"""Check the active contrasts before inspecting the late continuation."""
from report import *
if __name__=='__main__':
    z = data(HERE/'natural.npz')
    accounting()
    for t in (32768,STOP):
        pair(data(HERE/f'paired{t}.npz'),z['ids'])
    pair(data(HERE/f'paired{STOP}_repeat.npz'),z['ids'],False)
    nt = data(HERE/'natural_repeat.npz')
    nat(nt,native_array(),False)
    v = data(HERE/f'terminal{END}_repeat.npz')
    causal(v,False)
    rhythm(v,False)
