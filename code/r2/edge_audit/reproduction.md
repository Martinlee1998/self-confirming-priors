# B20 edge and deployment audit

Run here with CPython 3.10+ (64-bit; assertions enabled). The first two
scripts use only the standard library; independent R2 replay uses NumPy.
No model inference, training, provider calls, or simulator steps are involved.
The scripts read the original trajectories; they never alter those records.

## Inputs

Set these environment variables before running the commands:

* `B20_REPO`: v1.2.0 source checkout containing `revision/final`.
* `B20_CRAFTER`: Crafter 1.8.3 package directory containing `data.yaml`
  and the Python engine files. The reader verifies four recorded engine files.
* `B20_RELEASE_ROOT`: parent of the following extraction directories.
  Extract each v1.2.0 evidence ZIP into the matching directory below.
* `B20_NATIVE22`: R2 records directory containing `I_42110001`,
  `Q_42110001`, `S_42110001`, `B_42110001` and the same prefixes for
  fits 42110002–42110004. This is only needed for the R2 follow-up.
* `B20_OUT`: optional output directory, defaulting to `outputs/r2/edge_audit` below the repository root.
  Use the same directory in every step.

| ZIP | Extraction directory below B20_RELEASE_ROOT |
|---|---|
| Incremental_AE_numerical_control_20261120.zip | revision_all/ae/evidence |
| Incremental_B_numerical_control_20261120.zip | revision_all/b/evidence |
| Incremental_BC_native_20261120.zip | revision_all/c/evidence |
| Round3_evidence_20261120.zip | revision_round3/round3/evidence |

Use only request timing from BC. Its historical B graphs do not replace
the corrected graphs from the B numerical-control archive.

## Execution (PowerShell)

```
python -B witness_audit.py
python -B b20_reduce.py
$env:B20_JOINT = 'Q'
python -B validate_native22.py
python -B schedule_outcomes.py
```

The first two commands suffice for the original data. For the last two,
use R2 records as above. In a POSIX shell replace the third line by
`export B20_JOINT=Q`. Without this variable the joint edits are omitted.

## Reading the outputs

* `analysis_plan.md` records what was known and what was decided at each
  stage. `physical_proofs.md` gives the engine rules and dependency chains.
* `independent_witnesses.json` covers all 462 directed, non-self pairs in
  120,896 trajectories from five banks on maps disjoint from B20 acquisition
  and evaluation. The independent unit here is a witness of feasibility,
  not a new fitted policy: some controllers recur across banks. Each witness
  gives the compressed file, one-based line number and achievement steps.
  `intervention_edges.json` is written before scanning any B outcomes.
  `descriptive_witnesses.json` additionally counts the 39,424 corrected B
  trajectories. This broader census changes no classification among the
  observed N or ES additions.
* `edge_summary.json` counts additions over 16 graphs per rule and depth.
  There are 34 active and 428 inactive ordered pairs per initial graph.
  At K=64, N added 99 prerequisite and 16 order-free instances, ES 68
  and 128. The 27 distinct additions comprise ten physical dependencies
  and 17 pairs witnessed both ways; none required an unresolved or reversed
  classification. `edge_evidence.json` and `classified_by_stream.json`
  give the identities. For G, `g_edge_classification.json` adds three
  order-free identities using the same independent ledger.
* `frozen_summary.json` and `behavior_by_stream.json` separate requests,
  request-bearing episodes, eligibility and placement. For example, 446
  ordinary requests under the unmodified prior occurred in 438 episodes.
  All 276 successes first collected stone within that same placement
  command. Of those paired episodes, 272 never had placement available
  under N at K=64; three could request it but did not; one succeeded.
* `soft_contrast.json` reports a separate 2-policy × 6-proposal × 24-map
  panel. Its cow hits were 61→89, including 24→53 outside cow requests.
  Its coverage was 859→845. These are not the B20 soft-only results.
* `native22_independent.json` compares R2 arms against their unedited
  parents. Each total is over four fits × four streams × 64 common maps.
  Pair maps within fit and stream and resample the four fit means, not
  all 1,024 rows. The 95% ranges are descriptive percentiles across all
  256 ordered fit resamples. The recorded B20 `soft_only` metadata says
  `initialization=raw` on all 1,024 rows; graph matrices instead match the
  ten projected soft scores exactly (seven active edges removed). Use the
  arm and graph, not this metadata field, to identify that condition.
* Adding only collection→placement to the initial graph reduced placement
  from 276 to zero. In the 23 learned graphs that added it, three other
  physical predecessors also became active. Restoring that one directed
  score raised placement by four for N and three for ES; restoring all
  four raised it by 289 and 132. Graphs without these additions are
  retained unchanged in the comparison. These are frozen graph edits,
  not a change in the simulator's inventory rules.
* `schedule_contributions.json` decomposes each one-step minus ordinary
  comparison into all 22 achievement counts. The eligible set is ordinary
  support; the draw set contains only the tied best immediate unlocks.
  Placement has no active outgoing edges in any tested graph, so its
  unlock score is zero. All 142 one-step placement requests came after
  collecting stone. N gained 12 placements; initial and ES lost 266 and
  165. Gains in tables, wood pickaxes and stone collection dominate the
  overall coverage increases on all three graphs. Per-achievement intervals
  are descriptive, not tests corrected for simultaneous comparisons.

The independent validator replays the decision logic and graph changes
from the logs. All 3,072 repeated baseline evaluations exactly matched the
old actions, decisions, stopping events and achievement steps. All 1,600
unchanged edits checked against their learned parent did likewise.
No source path from a historical submission or manuscript is required.
