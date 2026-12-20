"""Recompute every reported family directly from retained per-start values."""
import report
import transition
import bad
import coupling
import effects
import late

def main():
    p=report.load(131072,0)
    q=report.load(131072,1)
    r=report.load(65536,0)
    report.panel(p,p,131072,0,q)
    report.panel(q,p,131072,1,p)
    report.panel(r,r,65536,0)
    for rep in range(2):
        transition.show(rep)
        bad.report(rep)
        coupling.show(rep)
    late.show()
    effects.report()

if __name__=='__main__':
    main()
