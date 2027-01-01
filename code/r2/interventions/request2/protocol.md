# Does using the learned ranking at request two explain its effect on coverage?

In the earlier channel experiment (42711000–42711063), with ES eligibility
fixed, the two constant rankings first disagreed at request two in 754 of
1,024 paired episodes. This motivated the following test, specified before
running the switches. Use a new map bank; do not select maps or episodes
with different second requests.

## Intervention

At every query, use the same frozen ES graph E for eligibility. For ranking,
E retains the empirically contradicted additions; R restores just their
original scores. Use the existing 16 Pro 2 graph pairs (four 20,000-update
policies 42110001–42110004 and four streams each). Each policy acts on its
own graphs. An eligible request scores one point for each unfinished target
that would become unblocked in the ranking graph if the request succeeded.
Choose uniformly among maximizers in canonical order. If E has no roots,
use its ordinary fallback. The intervention changes neither the action policy
nor eligibility. It does not force any particular request or achievement.

Change the ranking graph at the *second request* (not the second action,
achievement, or distinct target). Run all four schedules:

- constant_R: R throughout;
- second_E: E only on request two; otherwise R;
- second_R: R only on request two; otherwise E;
- constant_E: E throughout.

Check the common opening: at the empty mask the 16 graph pairs have
identical highest-ranked sets under E and R given E eligibility. Thereafter,
outcomes may differ even if the ranking rule has switched back, because
the second request can change the trajectory.

## Pairing and checks

Re-run constant_R and constant_E on 42711000–42711063 only as controls.
Compare trajectories with the earlier lock_E_rank_R and lock_E_rank_E
records. Report any discrepancies by fit, map, stream and arm. Do not
combine these maps with the new results.

Use all maps 42911000–42911063 for the four paired schedules. Keep the
same starts, primitive-step action draws, query-indexed selection draws,
inference width 32 and budgets (192 actions per request, 24 requests,
1,024 actions overall). No learning. Keep all 1,024 matched groups,
including episodes without a second request or with identical choices.
The unit for uncertainty is a fitted policy, not a map or a stream.
Document numerical discrepancies rather than dropping rows. Missing or
invalid records preclude a complete comparison.

## Contrasts

The outcome is the number of distinct achievements by the end of the
episode. Two paired contrasts measure the effect of using E rather than R
at request two under the two remaining schedules:

1. second_E minus constant_R (R at all other requests);
2. constant_E minus second_R (E at all other requests).

Report both. The interaction is contrast 2 minus contrast 1. Compare each
with the total constant_E minus constant_R. Report the complementary effects
of switching all other requests while holding request two fixed: second_R
minus constant_R, and constant_E minus second_E. An explanation based on
the second request alone predicts no remaining effect of other requests
at either fixed second ranking. Do not infer equivalence from a small
estimate or treat differences in the number of planting requests as randomized
planting interventions.

For each contrast, average paired differences over the 64 maps and four
streams within a policy, then weight the four policies equally. Give each fit's
contrast and the mean with descriptive 95% percentile intervals using all
256 ordered whole-fit resamples and linear quantiles. Report second-query
availability, choices and achievement counts for interpretation.
