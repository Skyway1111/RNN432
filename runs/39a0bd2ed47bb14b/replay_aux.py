"""One complete synchronized GPU group in each exploratory intervention."""
from acquire import *
from pack import load
from cap import Capped
from reset import BRANCH,GRID,erase


def main():
    src = saved('prefix',F,'state')[:GROUP,0]
    ix = load(HERE/'pred.npz',['sites'])['sites'][:GROUP]
    kernel = setup()
    for tag in ('cap','reset'):
        if tag=='cap':
            tr,state,grid = Capped(kernel),src,ACTIVE
        else:
            tr,state,grid = Trainer(kernel,GROUP,BRANCH),erase(ix,src),GRID
        tr.start(state,CUT,F+2000000,ix)
        obs = tr.frames(CUT,grid)
        if tag=='cap':
            obs['caplog'] = tr.tape.cpu().numpy().reshape(GROUP,-1,5)
        full = saved(tag,F)
        assert list(full)==list(obs)
        for k,v in obs.items():
            np.testing.assert_array_equal(v,full[k][:GROUP])
        print('Exact replay',tag,F,GROUP,digest(*obs.values()))
    resources()


if __name__=='__main__':
    main()
