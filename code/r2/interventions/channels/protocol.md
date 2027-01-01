# How learned edges affect one-step lookahead

Protocol fixed before scoring the crossed schedules. In the omitted-stone
experiment, keeping ES's empirically spurious additions improved lookahead
coverage even though they are not strict prerequisites. Do these edges act by
changing which targets can be requested, or by changing the rank of a request?

## Intervention

Use the existing 16 frozen ES graphs E from the Pro 2 study (four 20,000-update
controllers 42110001 through 42110004, four acquisition streams per controller).
R is that graph with the same spurious additions as in the opening experiment
reset to their original scores, leaving other edges untouched. Use the entire
graph assigned to each channel at every decision. There is no graph update,
probing, controller selection, or switching by request index.

In lock_X_rank_Y, X supplies eligibility and Y supplies the ranking, each E or R.
Let U be the unfinished achievements. Roots of a graph are members of U without
an active predecessor in U (strictly above 0.5). When X has roots, consider only
those roots. Score candidate j by the number of other targets that become roots
of Y after deleting j from U, excluding targets already roots in Y. Equivalently
count targets for which j is the only remaining predecessor in Y. A candidate
can itself be blocked in Y; Y never vetoes an X candidate. If Y has no roots,
the same before/after score applies. If X has no roots, bypass ranking and
use X's original minimum-obstruction fallback. Choose uniformly among tied
winners in the original target order using the shared decision draw. The two
diagonal treatments reduce exactly to the original lookahead rule.

## Pairing and estimands

Re-run all four arms in the same fixed-width 32 evaluation; reuse initial states,
action-indexed draws, and query-indexed draws within fit, stream and map. Keep
all runs, 192 actions per request, 24 requests, 1,024 actions total. Original
42140000..42140063 and previous replication 42611000..42611063 are historical
panels. Compare both diagonal arms against archived EE and RR traces. New maps
42711000..42711063 are the primary confirmation panel. Do not pool panels.
Each bank has 1,024 episodes per treatment, not 1,024 independent fits.

The primary outcome is the number of distinct achievements at episode end.
Let XY denote lock_X_rank_Y, not the earlier first/later switch. Estimate
the following paired contrasts on new maps, then report the same contrasts
separately on both historical banks:

- Total: EE - RR.
- Eligibility only: ER - RR; ranking only: RE - RR.
- Interaction: EE - ER - RE + RR. Together these three terms sum to the total.
- Also report EE - RE and EE - ER, the eligibility and ranking effects when
  the other channel already uses E. Do not assign the interaction to one
  channel or interpret a small estimate as proof of no effect.

Average within fit over all 4 streams and 64 paired maps equally. Report the four
fit estimates and their mean with 95% percentile intervals over the 256 ordered
whole-fit bootstrap samples, conditional on these graph and map sets. Secondary
diagnostics: placements, planting, first sapling requests, changes of selected
request relative to RR, fallback counts and number of choices blocked in Y.
These counts describe the schedules, not additional independent samples.
Check common prefixes, every score by a separate root recount, and archived
controls. Report any replay differences before interpreting results. Do not
replace seeds, incomplete cells or fits based on outcomes. A partial panel
cannot produce the primary comparison.
