# The runner-up

A 432-parameter recurrent network, taken apart. The Alignment Research Center trained a 16-neuron ReLU RNN to read
ten numbers one at a time and point to the position of the second-largest, published its weights, and
[asked whether anyone could explain them](https://www.alignment.org/blog/algzoo-uninterpreted-models-with-fewer-than-1-500-parameters/).
This repository tracks what we can explain about the computation and where it still breaks down. The site
explains the findings to a first-year student with figures computed live from those weights.

**The site:** https://skyway1111.github.io/RNN432/

## Where it stands
[ARC’s challenge](https://www.alignment.org/blog/algzoo-uninterpreted-models-with-fewer-than-1-500-parameters/)
asks for a mechanistic estimate of accuracy competitive with random sampling at equal compute.
[Integrating the winning regions](research/angles/integration.md) gives two candidates.
The refined rank calculation beats independent sampling in aggregate at nine arithmetic budgets
on six networks with two levels of Gaussian weight noise. The faster gap calculation wins four
comparisons against warm float64 sampling on each network. Rebuilding its grid or using
float32 sampling can reverse that result. The [benchmarks](benchmarks.md) cover costs and controls.

To explain how these comparisons form, start with the [smallest learner](research/findings/basins.md).
After two gates learn opposing signs, their [thresholds and fluctuations](research/findings/overlap.md)
predict the growth of all ten weights. Removing one source of noise from both Adam moments
can trigger an [oscillation](research/findings/stability.md) thousands of updates later.

## Run the research swarm

[Start or resume five investigations](swarm/README.md) with one conductor.
Run `python -m az.swarm init`, then `python -m az.swarm board --all` for the local evidence and queue.
The [size comparison](research/findings/sizes.md) covers all five seeds at 10, 32 and 432 weights.

## What is here
- `web/` is the site. It opens from disk with no build step: `web/index.html` is the story, `web/explorer/` a 3-D
  sandbox for clicking any neuron or weight. `python -m web.build` regenerates `web/data.js` from `results/`;
  `python -m web.check` is the site's gate (headless Chrome via Playwright); `python -m web.card` renders the social
  card.
- `research/` holds the account: `research/README.md` indexes the findings, one topic per file, each fact linked to
  its raw output.
- `az/` is the model's library: weights, batched forward pass, traces, the rare-event yardstick. `python -m az.check`
  runs its gate.
- `experiments/` holds one script per measurement, each opening with the question it answers; `results/` holds their
  committed outputs, which every number on the site is read from.
- `data/` holds the example model and training checkpoints for five seeds at each of three sizes, as ARC released
  them.

## Credits
The network and its siblings are ARC's. Earlier analyses found the record keeper, the jump and three of the
comparators (ARC), the fourth comparator
([Chen](https://drive.google.com/file/d/1USCD1LPa6hXMTj7PAO6Jmc4dVdxemZY3/view)), a linear fit for the comparators
([Goldowsky-Dill](https://gist.github.com/NixGD/2651be79bfd22bcb13d1f609f23439a4)) and the clock-like readout
([Keane](https://gist.github.com/mrsirrisrm/d6850ff8647d1ed2f67cc92d5bce3ed0)); this account builds on theirs. The
site's typefaces are Fraunces and Source Serif 4, under the SIL Open Font License (`web/fonts/OFL.txt`).
