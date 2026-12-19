"""Label identities. Exchanges among the ten inputs preserve the joint law of ranks and smoothing."""
import numpy as np
import torch as th
from scipy.integrate import quad
from scipy.special import digamma

from spec import PILOT
from train import labels


def expected(n=10):
    # U_A > U_B > U_C. For j below the runner-up, residual v_j=Y-q_j is
    # pL(e_B-e_A), for j=A, (1-pA)(e_B-e_C), for j=B zero.
    power = 2*(n-2)/n**2
    both_low = (n-2)*(n-3)/(n*(n-1))
    high_low = 2*(n-2)/(n*(n-1))
    pL2 = 2/(n*(n+1))  # 1-U_A divided by 1-U_A+U_B is Beta(1,n-1)
    # Integrate (1-U_A)U_C/[(1-U_A+U_B)(1-U_B+U_C)] over uniform spacings.
    cross = (n-2)*quad(lambda z: -2*z**n*np.log(z)/(1+z), 0, 1, epsabs=1e-14)[0]
    overlap = both_low*2*pL2 + high_low*cross
    entropy = ((n-1)*digamma(n) - digamma(2) - (n-2)*digamma(n-1))/n
    return power, overlap, entropy


def sample(x):
    order = x.argsort(-1)[:, -3:][:, ::-1]
    y = np.eye(10)[order[:, 1]]
    t, c = (labels(th.from_numpy(x), j).numpy() for j in (9, 8))
    v, u = y-t, y-c
    stats = []
    for target, resid in [(t, v), (c, u)]:
        prior = target.mean(0)
        rank = np.take_along_axis(target, order, 1).mean(0)
        entropy = -(target*np.log(target.clip(1e-300))).sum(1).mean()
        second_moment = x.T@resid/len(x)
        stats.extend([*prior, *rank, entropy, (resid**2).sum(1).mean(), *second_moment.ravel()])
    return np.r_[stats, (v*u).sum(1).mean(), (v*c).sum(1).mean(), (u*t).sum(1).mean()]


def quartet_check():
    from experiments.reversal import cases
    q = cases(9,1,PILOT,4096)
    x = np.concatenate([np.repeat(q.prefix[:,None],2,axis=1),
                        np.repeat(q.suffix[None],2,axis=0)],axis=3)
    t = labels(th.from_numpy(x).reshape(-1,10),9).reshape(2,2,-1,10)
    y = th.eye(10,dtype=th.float64)[th.from_numpy(q.target)]
    h,l = th.from_numpy(q.mass)
    mass = th.stack([h,l])[:,:,None]
    assert ((t-y)*mass).sum(1).abs().max().item() < 5e-16
    assert (t-y).sum(0).abs().max().item() < 5e-16
    z = th.randn(t.shape,dtype=th.float64,generator=th.Generator().manual_seed(PILOT),requires_grad=True)
    def ce(target):
        losses = th.nn.functional.cross_entropy(z.flatten(0,2),target.flatten(0,2),reduction='none')
        return (losses.view(2,2,-1,1)*mass).sum((0,1,3))/2
    interaction = ((y-y.flip(0))*z).sum((0,1,3))
    error = ce(y)-ce(t)+h*l/(2*(h+l))*interaction
    grad = th.autograd.grad(error.sum(),z)[0]
    assert error.abs().max().item() < 3e-15 and grad.abs().max().item() < 5e-16
    print(f'4096 pilot quartets, both marginal identities exact to 5e-16, '
          f'max CE identity error {error.detach().abs().max():.3g}, gradient {grad.abs().max():.3g}')


def audit():
    power, overlap, entropy = expected()
    print('Gaussian teacher check. X iid N(0,1). A,B,C global top 3, Y=e_B, vj=Y-projected(j).')
    print('If j=A, vj=Phi(x_C)/(Phi(-x_B)+Phi(x_C))*(e_B-e_C). If j=B zero.')
    print('For a lower position vj=Phi(-x_A)/(Phi(-x_A)+Phi(x_B))*(e_B-e_A).')
    print('For exchangeable ranks P(two low)=56/90, P(high/low)=16/90. Dirichlet(1,1,1,8) spacings.')
    print('E(vj.vk)=(56/90)*4/110 + (16/90)*8*integral_0^1 -2 z^10 log(z)/(1+z) dz.')
    print(f'E(v10.Y)=E||v10||^2={power:.10f}, E(v10.v9)={overlap:.10f}, retained by C={(1-overlap/power):.10f}')
    print(f'Both soft teachers have mean entropy {entropy:.9f} nats, rank target (.08,.84,.08), class prior .1.')
    print('For fixed other nine, H*T_H+L*T_L=H*e_M+L*e_S. Middle exact.')
    print('p independent of H+L, Beta(1,8) becomes Beta(2,8) on high, Beta(1,9) on low.')
    print('The ideal projected argmax achieves R=0 at its own position, H=5/256, L=511/512, middle=1, natural accuracy=.900390625.')
    print('Swapping M,S leaves H,L fixed, orientation-averaged target exact at each suffix.')
    print('Hence every one-coordinate conditional mean and E[x_i Y_j] stay fixed.')
    print('Natural CE minus projected CE = -E[HL I/(2(H+L))], I the signed four-margin interaction.')
    quartet_check()
    rng = np.random.default_rng(PILOT+1)
    data = np.array([sample(rng.normal(size=(16384,10))) for _ in range(64)])
    mu, se = data.mean(0), data.std(0, ddof=1)/np.sqrt(len(data))
    truth = np.r_[np.full(10,.1), .08, .84, .08, entropy, power, np.zeros(100)]
    err = np.abs(mu-np.r_[truth,truth,overlap,power-overlap,power-overlap])
    print(f'PCG64 {PILOT+1}, 2^20 inputs. Maximum |estimate-identity|/SE over 233 checks {max(err[se>0]/se[se>0]):.4f}.')
    for j, name in enumerate(('T','C')):
        z = mu[115*j:115*(j+1)]
        print(name, 'prior', *np.round(z[:10],6), 'rank', *np.round(z[10:13],6),
              f'H={z[13]:.6f} power={z[14]:.6f} max_abs_linear_delta={max(abs(z[15:])):.6g}')
    print('v10.v9, v10.C, v9.T empirical means', *np.round(mu[-3:],7), 'MC SE', *np.round(se[-3:],7))
    print("Exactly zero residual columns, zero sampling SE", int(sum(se==0)))
    assert np.all(err <= 6*se) and sum(se==0) == 20


if __name__ == '__main__':
    audit()
