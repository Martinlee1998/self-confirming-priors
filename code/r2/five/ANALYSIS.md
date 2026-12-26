# Five-target analysis

Run these CPU-only reductions in the directory containing the scripts and
the result trees. They require Python 3.10+ and the original release containing
`code/`, `data/raw/study*.tar.gz`, and `data/llm/parsed_outputs/`.

```bash
release="$(cd ../../.. && pwd)"
python3 -B archive_audit.py --release "$release"
python3 -B reduce_five.py --suite study1 --release "$release"
python3 -B reduce_five.py --suite study2 --release "$release"
python3 -B reduce_five.py --suite study3 --release "$release"
python3 -B reduce_five.py --suite study4 --release "$release"
python3 -B reduce_five.py --suite study5 --release "$release"
python3 -B reduce_five.py --suite full --release "$release"
python3 -B reduce_width.py --suite study2
python3 -B reduce_width.py --suite study4
python3 -B prefix_diagnostic.py
```

The default paths are `results/formal/` for the width-32 runs and
`width1/formal/` for the width-one N controls. All outputs go to `analysis/`.
Use a separate output directory for each dataset. No engineering pilots enter
the reductions. For acquisition studies, `*_runs.csv` may include completed
controllers while others are still running. Use the group JSON only after all
controllers in that group finish. Study 1 and width comparisons require
complete panels.

## Which comparison answers which question?

- `study*_archived.json`: recomputation from the original archived rows.
  `study*_H4.json`: fixed-width rerun on the same starts and random streams.
  H4 means the original four PPO policies; BC2 is the separate two-policy
  imitation check. Comparing archive and rerun is a numerical reproducibility
  check. It does not isolate batch width, since historical cuDNN settings and
  hardware may differ. For the old evaluators, the final loop check sometimes
  counted an extra iteration after all targets were hit. `archive_extra_step`
  counts these rows separately; comparisons use the executed action count.
- `study{2,4}_width1_vs_32.json`: the N rule only, identical device, input
  bank, policy, code, random keys, and numerical flags. Width changes in both
  forward inference and action softmax. The statistic is width 32 minus 1.
  `action_first` counts the first unequal primitive draw on common request
  and action histories. `query_first` identifies prior scheduler divergence;
  subsequent actions are not counted as numerical disagreements on matched
  histories. `identical` counts complete matching actions and endpoints.
  Missing counter keys denote zero. The completed control uses 40/100;
  the 20-map diagnostic does not produce a full-effect estimate.
- `full_H4.json` and `full_BC2.json`: matched-bank depth and timing. P1 and
  P2 use their respective MC20 maps and streams 301/302. CD and DE reuse P2
  starts and keys with only the indicated adjacent relation reversed. They
  are not extra independent maps. BC2 reports both fits without extrapolating
  four-policy intervals.
- `schedule_agreement` in the matched-bank summaries counts paired episodes.
  `same_schedule` means equal target, mask and action index on every request;
  `same_schedule_and_pairs` also compares challenged pairs. Both differ from
  agreement of final progress or complete action traces.

## Arm names

- O: frozen canonical graph; F: frozen corrupted graph (Study 5: unmodified
  language projection); N: ordinary acquisition. S is the learned symmetric
  prior, named D in the original Study 2 code. X is the order-informed control,
  named E in the original Study 3 code. Neither is DTC.
- LegacyES and LegacyG use the original action-step tie draw. ES and G use
  the decision-indexed challenge draw. The ordinary draw is always step-based.
  G, Delay2 and Delay3 start each world with one, two or three ordinary
  queries, respectively. The delay is counted in scheduler queries, not masks.
- ES, SingleRandom and SingleUQ use single blockers. WideDI, WideRandom and
  WideUQ use the wider eligible set. WideDI draws among tied zero scores;
  WideSkip returns to ordinary selection if the highest score is zero. When
  there is no unblocked target, the single-blocker score is one minus
  the fallback probability of the blocked goal. Multi-blocker scores in this
  case are recomputed from the two distributions.

## Reading the output

- Per-run CSV rows identify a prior, controller, stream, and arm. Frozen R
  averages the 100 held-out maps; the other behavioral counts refer to
  acquisition. Contrast signs follow the label, left minus right. Subtract
  within a controller, stream and map, average within stream, then average
  the two streams within fit. The H4 interval enumerates all 256 ordered
  resamples of four fits and uses linearly interpolated 2.5/97.5 percentiles
  as in the prior release. World t intervals for Studies 1–5 condition on
  the acquired graphs and pool the eight paired values within each map.
- `full31` means exact agreement of target distributions on all 31 nonfinal
  masks, `full5` agreement on the five reachable prefix masks, and
  `graph_exact` exact canonical active edges. `TV31` and `TV5` are the mean
  total variation distances to O on those sets. `direction_full` means the
  correct focal edge active and reverse inactive; `direction_partial` means
  both at 0.5. Call this partial repair only for an injected reversal, not a
  symmetric initialization. These are separate from full scheduler agreement.
- `ordered` counts strict correct focal orders across 40 acquisition maps.
  `focal_challenges` counts explicit requests of the earlier target against
  the later blocker, while `focal_requests` includes ordinary requests of
  that target. `focal_challenge_ordered` counts a correct order in the same
  world, not necessarily within the challenge window. `focal_hit_in_window`
  counts the requested focal target actually hit within its request window.
  Focal metrics apply to the four injected reversals, not Study 5.
- `prefix_reached` counts worlds that reached the prerequisites before the
  focal pair; `prefix_mask_queries` counts scheduler calls at that prefix.
  `first_challenge_step_sum` and `first_challenge_ordinal_sum` have denominator
  `challenge_worlds`; `focal_first_step_sum` and `focal_first_query_sum` use
  `focal_request_worlds`. Steps count prior actions from zero. Ordinals
  start at one. An absent denominator cannot define a mean timing.
- `matching_action_pairs` counts other equivalent frozen arms compared with
  this arm over all evaluation maps. Summing across arms counts each
  unordered pair twice. `tv_scores_checked` counts direct counterfactual
  checks against the logged scores. `ties` counts challenges with at least
  two tied best candidates, including the uniform random rule.
- `paired_secondary` gives within-fit differences of graph rates, distances,
  evidence counts or held-out native returns with the same weighting and H4
  resampling as for R. The graph-rate contrasts are proportions, not numbers
  of independent fits or a confidence limit on a population of new fits.
