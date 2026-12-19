from position_signal import *

def matched(seeds,initial):
    # keep recipient's label map but give each body the previous initialization
    b,T=map(np.stack,zip(*(setup(s) for s in seeds)))
    w=np.stack([zoo.flat(zoo.initialize(s)) for s in initial])
    c=np.repeat(w,8,axis=0)
    return simulate(c,(16,10),(16,128,512,1024),16,teacher=t.from_numpy(T.reshape(-1,10,10)),**modes['soft']).reshape(len(seeds),8,4,432)
def main(group,tag):
    tic=process_time()
    block=4
    z=[]
    for i in range(0,len(group),block):
        s=group[i:i+block]
        own=matched(s,s)
        sw=matched(s,np.roll(group,1)[i:i+block].tolist())
        ref=np.load(folder/f'predict_{s[0]}.npz')['soft']
        np.testing.assert_array_equal(own[:,:,1:],ref[:,:,[0,2,4]])
        z.append(np.stack([own,sw],axis=1))
    rows=np.concatenate(z)
    output(folder/f'{tag}-swap.npz',weights=rows)
    print('swap',tag,rows.shape,sha256(rows.tobytes()).hexdigest(),process_time()-tic)
if __name__=='__main__':main(*{'dev':(dev,'dev'),'held':(held,'held')}[sys.argv[1]])
