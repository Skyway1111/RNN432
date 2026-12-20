"""Secondary lower-noise check on the same j=0 directions. All primary cases unchanged."""
from experiment import *
from experiment import cases as primary

def cases():
    yield from primary()
    for b in range(6):
        z=rng(5541000+b,0).normal(size=432)
        yield b,0,0,read_model(b)+.002*z

def lower(first,last,stride=1):
    c,x,names,q=rules()
    for i,(b,j,s,w) in enumerate(cases()):
        if i in range(first,last,stride) and s==0: predict(i,w,c)

if __name__=='__main__': lower(*map(int,sys.argv[1:]))
