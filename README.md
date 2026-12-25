# The runner-up

A 432-parameter recurrent network, taken apart. The Alignment Research Center trained a 16-neuron ReLU RNN to read
ten numbers one at a time and point to the position of the second-largest, published its weights, and
[asked whether anyone could explain them](https://www.alignment.org/blog/algzoo-uninterpreted-models-with-fewer-than-1-500-parameters/).
This repository tracks what we can explain about the computation and where it still breaks down. The site
explains the findings to a first-year student with figures computed live from those weights.

**The site:** https://skyway1111.github.io/RNN432/

**[Read the research TLDR](research/TLDR.md)** · [Find a study](research/evidence.md) · [Browse the findings](research/README.md)

## Where it stands

A 10-weight network gives our strongest account of learning. Once two gates compare
both signs, [their boundaries and fluctuations](research/findings/schedule.md)
predict the next million updates. With 432 weights we can [redirect which unit
detects a record](research/findings/assignment.md) and [reverse a chosen connection’s
response](research/findings/connections.md). Predicting the entire circuit from
initialization remains open. We can [search for a training set](experiments/lessons/README.md)
for a given start. With fresh batches after 8,192 updates, the previously fastest
course [remained fastest or tied on 55 of 64 starts](research/evidence/training_sets.md#does-the-chosen-course-survive-a-different-continuation).

Two copies of one start trained on different data share about half of their
[finish time](research/findings/clock.md), and 86% if they split at update 2,048,
when accuracy hardly hints at it. Redrawing one weight at birth loses a fifth of what
the start contributes. By 4,096 most small pushes heal. [Why some starts do
better](research/findings/fate.md) is still open.

[ARC’s challenge](https://www.alignment.org/blog/algzoo-uninterpreted-models-with-fewer-than-1-500-parameters/)
asks for a mechanistic estimate of accuracy competitive with random sampling at equal compute.
In a [held comparison](research/evidence/arc.md) on perturbations of 192 new networks,
[integrating late arrivals](research/angles/hybrid.md) gave 25.8% of independent
sampling’s mean squared error at equal arithmetic across 13 budgets. With grids
ready, weighted points gave 32.0% at equal CPU time across four budgets. Building
a new grid for each model lost the advantage. The hybrid still samples nine
inputs, leaving the full mechanistic explanation open.

## Recover the measurements

The [experiment index](research/evidence.md#archive) links the original reports,
scripts and data in the history of `master`. Use a full clone for replay.
The [ARC tables](research/evidence/arc.md#replay-the-sealed-comparison) and
[training results](experiments/lessons/README.md#replay) can be rebuilt without
training new networks or starting the swarm.

## Run the research swarm

[Start or resume five investigations](swarm/README.md) with one conductor.
Run `python -m az.swarm init` once, then `python -m az.swarm result centerline-transfer` to inspect a reviewed study.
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
- `data/` holds ARC’s example and checkpoints, a panel of trained networks and grids for estimating accuracy.

## Credits
The network and its siblings are ARC's. Earlier analyses found the record keeper, the jump and three of the
comparators (ARC), the fourth comparator
([Chen](https://drive.google.com/file/d/1USCD1LPa6hXMTj7PAO6Jmc4dVdxemZY3/view)), a linear fit for the comparators
([Goldowsky-Dill](https://gist.github.com/NixGD/2651be79bfd22bcb13d1f609f23439a4)) and the clock-like readout
([Keane](https://gist.github.com/mrsirrisrm/d6850ff8647d1ed2f67cc92d5bce3ed0)); this account builds on theirs. The
site's typefaces are Fraunces and Source Serif 4, under the SIL Open Font License (`web/fonts/OFL.txt`).
