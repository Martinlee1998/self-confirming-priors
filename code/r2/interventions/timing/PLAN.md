# Separating the opening request from later challenges

This design follows inspection of the existing matched streams. We observed
the ES opening schedule on P2 and differences in later targets under G.
The tests below are fixed before running any new counterfactual or cap-one
trajectories. They are paired interventions on the same maps, not independent
replications of the earlier study.

## Histories held fixed: PPO, P2

Take both matched streams (301, 302) of each original controller
(2026081911–2026081914). For each world, start twice from the recorded
ES counts, pair memory, admitted world index, controller and game state.
Replay ES, and change only the first request to an ordinary draw in a second
lane (G for this one world). All later decisions follow ES in both lanes.
Use the archived ES pre-state again in the next world. Never carry the
second lane's changes forward.

The primary comparison is the paired difference in the probability of
observing B before C within a world, over the first eight worlds of each
run (64 pairs). These worlds all start with the reversal active by
construction; eight observations are needed to deactivate it. Report
opportunities (B challenged against C), first requests, and discordant
pairs. Include the worlds in which ES already makes an ordinary request.
Separately describe all ES histories with the reversal still active
at entry; their count depends on ES's own recovery time. Average within
each stream, then equally across two streams per fit for both comparisons.
A further check uses ES histories in which the initial A|C challenge is
suspended: the trajectories must coincide there. No downstream repair
rate is attributed to these one-world substitutions.

## Learning across worlds: challenge budget crossed with the opening

Use the same streams and PPO fits. The separate imitation replication, if
run, uses all four 4000-update fits 29001103–29001106, not the earlier two.
Compare ES against G, each with a cap of either one or three challenges per
world. Cross both factors on P2 (BC), CD and DE. Also compare both budgets
at a fixed two-request delay for CD and three-request delay for DE.
These two delays put the first opportunity after the mechanical prefix
when the prefix is completed in one request per target. For every rule
only the cap changes: once consumed, all further requests in that world
use the ordinary distribution. Ordinary opening draws do not consume a
challenge. Retain the one-per-mask and one-per-pair restrictions, cooldown,
retirement, buffered observations, windows, stopping rules and budgets.
Preserve each arm's own learning history throughout all 40 acquisition
worlds. Evaluate the resulting frozen graph ordinarily on the same 100
held-out maps per stream without challenges or learning.

Primary: change from cap three to cap one in full repair and mean frozen
progress for G on P2, two-request delay on CD and three-request delay on
DE. Count full repairs by agreement with the correct graph on all 31
nonterminal masks; report partial repairs separately (both directions at
0.5). The secondary contrasts are the budget effect within each remaining
rule, G minus ES at both caps, and their interaction (change in G minus
ES from three to one). Report all cells, including unchanged and adverse
results. Track the disputed challenge, first hit, next target, and paired
evidence in each world. Later opportunities can also differ through
earlier memory updates; the cap contrast measures the policy throughout
learning, not just a local effect on a selected subset of successful hits.
A later request after both disputed achievements are complete cannot cause
that observation.

## Pairing and replay checks

Use the original matched bank, prefix digests and common uniforms. For a
fixed actor, stream, phase and map, index ordinary and action draws by
primitive step and challenge ties by query ordinal, including ordinary
requests. Reuse P2 maps for CD and DE, not as independent observations.
Keep policy evaluation and softmax at width 32. Replay archived controls
and compare actions, choices, hits, counts, memory and frozen progress.
Stop on mismatches. Do not mix devices or historical protocols to fill
missing cells. A smoke test uses separate output and never enters analyses.

For each contrast, pair within fit, stream and map; give each stream equal
weight within a fit. Report the four fit differences and descriptive 95%
intervals from all 256 ordered resamples of four fits within a family,
using linearly interpolated percentiles. Do not pool controller families.
