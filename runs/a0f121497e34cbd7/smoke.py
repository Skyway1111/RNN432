"""Fast development gates. No held samples or starts."""
from spec import *
from assay import *
from az import model
from time import process_time


def run(n):
    p = Panel(DEV+909,n)
    cal = gaussian(DEV+910,n)
    for name in model.NAMES:
        tm = process_time()
        w = model.load(name)
        ids = forecast(w)
        mark = markers(w,p,ids)
        out = intervention(w,p,cal)
        assert mark['pred'][mark['c']]==out['j']
        assert mark['edge'][mark['c']]==out['rank'].argmax()
        assert all(np.isfinite(q).all() for q in out.values())
        print(name,'c,j',out['c'],out['j'],'max,pulse,binary,mid,two',
              *(round(out['sub/'+a][3]/n,5) for a in ('maximum','pulse','binary','mid','two')),
              'CPU',round(process_time()-tm,4))
if __name__=='__main__':
    import sys
    run(int(sys.argv[1]))
