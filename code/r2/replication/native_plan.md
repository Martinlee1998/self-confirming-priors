# Independent controller replication: validation proposals
Locked before training. Do not select fits or pools by outcome.
Question: does letting the controller make one ordinary request before
challenging improve held-out coverage over immediate ES?

Keep the nine projected E proposals (six Pro and three Flash, archived parsed
files), all slots with their original equal weights. Report distinct active
graphs and a descriptive equal-topology reweighting separately. Reuse the
archived 512-map teacher corpus and the original training code (4,000 updates,
Adam 0.00025, cyclic blocks of 32 by 8), changing only the random seeds to
41101003 through 41101010 inclusive. No checkpoint selection. The earlier
two fits remain separate. Conditional on this training corpus, these are
eight fits, not eight independent teacher samples.

PN: acquisition worlds 42410000..42410063 and 42510000..42510063.
Test worlds 42411000..42411127 and 42511000..42511127. Stream 0. Use paired
draws and identical fixed-width 32 inference within this panel, keeping all
worlds. Each N, ES and G graph after 64 worlds is frozen and evaluated in
both test banks under the ordinary scheduler. Evaluate each fixed initial
graph once on each bank and reuse its results across acquisition conditions.
Retain all logs, including failed challenges. Replicate original records for
a check of the evaluation kernel using the earlier actor separately.

Primary contrast G minus ES in number of distinct achievements at 1,024 actions.
Pair by fit, slot, acquisition bank, test bank and map, average within fit with
equal weights across the full crossing, then average fits. Report per-fit
values and 95% percentile intervals from 100,000 draws of eight entire fits
with replacement (numpy default_rng 20261231), conditional on proposals and
banks. Show each acquisition x test mean to separate acquisition from evaluation
variation. Secondary: G, ES and N vs fixed; G vs N; per-proposal values, signed
counts and challenge yields. No post-hoc selection or pooling with A, E or B.
For an incomplete crossing report missing cells and do not use a partial mean.
Infrastructure restarts keep the same seeds; failures are logged.
