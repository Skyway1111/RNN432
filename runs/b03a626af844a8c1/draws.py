from base import Paired, setup, memory, th, train

setup()
seed = 5551000
a = Paired(seed)
for t in range(16384):
    x,y = a.s.step()
    g = a.g
    g.graph.replay()
    g.age += 1
    d = th.nonzero(x.view(th.int32) != g.x[0].view(th.int32))
    if len(d):
        raw = train.stock_x(seed,t)
        draw = train.draw(g.seeds,th.tensor([t],device='cuda'))[0]
        print('mismatch t i j',t,d.tolist(),'max', (x-g.x[0]).abs().max().item())
        for w in (x,g.x[0],raw,draw):
            print(w[d[:,0],d[:,1]].tolist(),w.view(th.int32)[d[:,0],d[:,1]].tolist())
        print('random access exact stock, grouped?',th.equal(x,raw),th.equal(draw,g.x[0]),
              'target errors',(y!=g.target[0]).sum().item())
        break
else:
    print('no difference')
memory()
