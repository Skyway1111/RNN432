"""Inspect ordinary results and repeat early readout without waiting for interventions."""
from report import *

if __name__=='__main__':
    z = data(HERE/'natural.npz')
    nat(z,native_array())
    for age in FOCUS:
        v = data(HERE/f'terminal{age}.npz')
        causal(v)
        rhythm(v)
    print('passes',sum(ok for _,ok in passed),'of',len(passed))
