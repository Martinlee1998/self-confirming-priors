# Reproduce the challenge and scheduling experiments

Run the blocks from the repository root in one Bash shell on Linux or WSL.
Use Python 3.10 and NumPy 1.22 or newer to recompute the estimates from the saved trajectories. No GPU or
model API is needed for that step. Leave Python assertions enabled.

## Recompute from the records

The downloader verifies each ZIP in `../release_assets`. The first download
fetches the four new record archives; use `--interventions` instead of the four
`--asset` selections to fetch all five archives, including the weights. The other archives supply the controls
and the original graphs. Leave the two five-target reference ZIPs intact.

```bash
set -euo pipefail
p=code/r2/interventions
five=code/r2/five
z=../release_assets
d=outputs/interventions
ref=outputs/reference
ppo=$z/Five_target_records.zip
bc=$z/Imitation_records.zip
python revision/download_assets.py --asset history_records --asset channel_records --asset request2_records --asset transfer_records
python revision/download_assets.py --asset d_timeout --asset five_records --asset imitation_records
python revision/download_assets.py --asset native_records --asset lookahead --asset opening_records
for name in History_and_budget Graph_channels Second_request Transfer_evaluation; do
  python -m zipfile -e "$z/$name.zip" "$d"
done
python -m zipfile -e "$z/Opening_switch.zip" "$ref"
python -B code/r2/replication/opening_inputs.py --assets "$z" --out "$ref/inputs"
```

This function takes a records directory and a separate output directory.
The timing controls come from the original PPO and later imitation panels.
The channels check uses the earlier opening experiment; the second-request
check uses the channels records from the same run.

```bash
summarize() {
  local src=$1 dst=$2 family archive mode
  mkdir -p "$dst"
  python -B "$p/opportunity/opportunities.py" "$z/Incremental_D_timeout_20261120_portable.zip" --out "$dst/opportunities.json"
  for mode in fork panel; do
    python -B "$p/timing/reduce_timing.py" --five "$five" --root "$src/timing" \
      --records "$ppo" --mode "$mode" --family PPO --out "$dst/timing"
  done
  python -B "$p/timing/reduce_timing.py" --five "$five" --root "$src/timing" \
    --records "$bc" --mode panel --family BC --out "$dst/timing"
  for family in PPO BC; do
    archive="$ppo"
    if [ "$family" = BC ]; then archive="$bc"; fi
    python -B "$p/timing/reduce_next.py" --five "$five" --root "$src/timing" \
      --records "$archive" --family "$family" --out "$dst/timing"
  done
  python -B "$p/timing/reduce_confirm.py" --five "$five" --root "$src/timing" --out "$dst/timing"
  python -B "$p/timing/reduce_depth.py" --five "$five" --root "$src/timing" --out "$dst/timing"
  python -B "$p/timing/thresholds.py" --root "$src/timing" --out "$dst/timing/thresholds.json"
  python -B "$p/channels/reduce_channels.py" --inputs "$ref/inputs" --root "$src/channels" \
    --reference "$ref/opening" --out "$dst/channels"
  python -B "$p/channels/first_difference.py" --root "$src/channels" --out "$dst/channels/first_difference.json"
  python -B "$p/request2/reduce_request2.py" --inputs "$ref/inputs" --root "$src/request2" \
    --reference "$src/channels" --out "$dst/request2"
  python -B "$p/request2/planting.py" --inputs "$ref/inputs" --root "$src/request2" --out "$dst/request2/planting.json"
  python -B "$p/transfer/reduce_transfer.py" --inputs "$ref/inputs" --root "$src/transfer" --out "$dst/transfer"
  python -B "$p/transfer/reduce_edge.py" --inputs "$ref/inputs" --root "$src/edge" --out "$dst/edge"
}
summarize "$d" outputs/intervention_analysis
```

- `opportunities.json` counts timeout opportunities, hits and ordered pairs
  by graph. See [the field definitions](opportunity/README.md).
- `timing/fork_PPO.json` compares two openings from the same recorded history.
  `panel_PPO.json` and `panel_BC.json` follow each rule's own history as the
  challenge cap changes. The [next-request replay](timing/NEXT.md)
  changes one decision after a successful probe. The [new-map comparison](timing/CONFIRM.md)
  reports the original PPO fits, previous imitation fits and fresh
  imitation fits separately in `confirm_PPO`, `confirm_BC` and `confirm_newBC`.
  `timing/thresholds.json` gives the worlds and active requests at the eighth
  and ninth ordered observations for each CD and DE graph. Counts over all 40
  worlds include any observations after repair. The [DE follow-up](timing/DEPTH.md)
  tests all four challenge onsets on the same maps; `depth_*` reports the
  paired comparisons and checks both three-request arms against `confirm_*`.
- `channels/effects.json` crosses eligibility with ranking. The two letters
  here refer to those two roles, **not** to the first and later requests.
  `first_difference.json` locates the first different choice with eligibility
  held fixed. `request2/effects.json` switches the ranking at request two on
  a separate bank. Both directories include `episodes.csv`. The per-goal
  counts in `request2/planting.json` cover all episodes. Rescoring a mask
  with an edge removed identifies changes in choice, not in eventual reward.
- `transfer/effects.json` compares policies on the same donated graphs;
  `cells.csv` separates training stage, recipient and donor. The two
  checkpoints of a recipient belong to one training path.
- `edge/effects.json` reports the [single-gate intervention](transfer/edge_plan.md).
  All five arms use learned eligibility. In four arms the ranking changes only at
  request two. The fifth uses the learned ranking on every request.

## Repeat the rollouts

Use Linux or WSL, CUDA, Python 3.10 and the [rollout packages](../../requirements-rollout.txt).
The recorded runs used PyTorch 2.13.0+cu130, RTX 4080 Laptop for five targets
and RTX 5080 for 22. Both use inference width 32. Device or library changes
can change sampled actions. A control mismatch stops the comparison.

Keep the variables and reference data above. Use a fresh rerun directory.
The five-target setup extracts PPO weights from the timeout archive.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
r=outputs/intervention_rerun
b=code/r2/replication/teacher_coverage_extension
k=code/r2/native22
ae=$ref/ae
python revision/download_assets.py --asset transfer_weights --asset round3 --asset replication_weights --asset native_weights --asset ae_corrected
python -B "$five/prepare.py" --runtime "$r/runtime"
python -m zipfile -e "$z/Transfer_weights.zip" "$ref"
python -m zipfile -e "$z/Replication_weights.zip" "$ref/replication"
python -m zipfile -e "$z/Frozen_native_controllers.zip" "$ref/native"
python -m zipfile -e "$z/Incremental_AE_numerical_control_20261120.zip" "$ae"
```

For a short timing check, add `--smoke` to a single PPO **fork** command.
The panel's frozen controls require all 40 acquisition worlds.

```bash
timing=(python -B "$p/timing/run_timing.py" --five "$five" --runtime "$r/runtime" --workers 4 --out "$r/timing")
for f in {2026081911..2026081914}; do
  for mode in fork panel; do
    "${timing[@]}" --actor "$f" --records "$ppo" --mode "$mode"
  done
done
for f in {29001103..29001106}; do
  "${timing[@]}" --actor "$f" --records "$bc" --mode panel \
    --bc-code "$b" --bc-models "$ref/replication/models"
done
```

Replay the request following a successful challenge on the same streams.
Then run the cap replication and the DE onset comparison from scratch on
streams 851 and 852. Neither requires a stored history. For each actor,
point to the directory that holds its weights.

```bash
next_run=(python -B "$p/timing/run_next.py" --five "$five" --runtime "$r/runtime" --out "$r/timing")
fresh_run=(python -B "$p/timing/run_confirm.py" --five "$five" --runtime "$r/runtime" --out "$r/timing")
depth_run=(python -B "$p/timing/run_depth.py" --five "$five" --runtime "$r/runtime" --out "$r/timing")
for f in {2026081911..2026081914}; do
  "${next_run[@]}" --actor "$f" --records "$ppo"
  "${fresh_run[@]}" --actor "$f"
  "${depth_run[@]}" --actor "$f"
done
for f in {29001103..29001106}; do
  args=(--actor "$f" --bc-code "$b" --bc-models "$ref/replication/models")
  "${next_run[@]}" "${args[@]}" --records "$bc"
  "${fresh_run[@]}" "${args[@]}"
  "${depth_run[@]}" "${args[@]}"
done
for f in {29001107..29001110}; do
  "${fresh_run[@]}" --actor "$f" --bc-code "$b" --bc-models "$ref/models"
  "${depth_run[@]}" --actor "$f" --bc-code "$b" --bc-models "$ref/models"
done
```

For the channels and second-request experiments, each controller acts on
its own graphs. Each command reads **one** graph input file.

```bash
for f in {42110001..42110004}; do
  args=(--ae "$ae" --kernel "$k" --inputs "$ref/inputs/$f.json" \
        --checkpoint "$ref/native/enriched_$f/checkpoint_20000.pt")
  python -B "$p/channels/channels22.py" "${args[@]}" --out "$r/channels/$f"
  python -B "$p/request2/request2.py" "${args[@]}" --out "$r/request2/$f"
done
```

## Transfer: use saved weights or train new ones

Choose **one** of these sources. The saved checkpoints include the matching
stage files required by the runner.

```bash
weights=$ref/transfer_fits
```

Alternatively, refit all eight controllers on the original full corpus
(5,888 starts, 5,882 nonempty, 208,582 teacher actions). This uses `unzip`
and `tar`. The 512-start demonstration sets belong to other experiments.
One invocation per seed writes both checkpoints without restarting Adam.
The trainer creates a new directory per seed and loads the corpus into RAM.

```bash
python revision/download_assets.py --asset bc_original
mkdir -p "$ref/bc"
unzip -p "$z/Incremental_BC_native_20261120.zip" experiments/capacity/teacher_corpus.tar | tar -xf - -C "$ref/bc"
weights=$r/transfer_fits
for f in {42110005..42110012}; do
  python -B "$p/transfer/train_transfer.py" --compute "$ae/dependencies/round2/compute" \
    --corpus "$ref/bc/corpus" --seed "$f" --out "$weights"
done
```

Each recipient acts on all 16 graph pairs. Pass the **directory** of graph
inputs here. The runner appends stage, recipient and donor to `--out`.
After all panels finish, call the same reduction function on the new runs.

```bash
for f in {42110005..42110012}; do
  for t in 4000 20000; do
    python -B "$p/transfer/run_transfer.py" --ae "$ae" --kernel "$k" --inputs "$ref/inputs" \
      --fit "$f" --stage "$t" --checkpoint "$weights/enriched_$f/checkpoint_$t.pt" --out "$r/transfer"
  done
  python -B "$p/transfer/run_edge.py" --ae "$ae" --kernel "$k" --inputs "$ref/inputs" \
    --fit "$f" --stage 20000 --checkpoint "$weights/enriched_$f/checkpoint_20000.pt" --out "$r/edge"
done
summarize "$r" outputs/intervention_rerun_analysis
```

## Refit the four confirmation controllers (optional)

Use the [five-target training environment](../replication/teacher_coverage_extension/RUN.md)
with PyTorch 2.5.1+cu121, not the rollout environment. These four fits share
the demonstrations of the previous imitation panel. Keep the trained and
downloaded models separate.

```bash
python revision/download_assets.py --asset demonstrations
python -m zipfile -e "$z/Replication_demonstrations.zip" "$ref/replication"
for f in {29001107..29001110}; do
  python -Bu "$p/timing/train_confirm.py" --bc-code "$b" --runtime "$r/runtime" \
    --corpus "$ref/replication/five/corpus.npz" --seed "$f" --out "$r/refit/models"
done
```

Return to the rollout environment. Run the `fresh_run` and `depth_run` pair for the four new fits with
`--bc-models "$r/refit/models"` and a clean output directory. The generic
trainer uses the same network, teacher data and sampling procedure as the
earlier panel; the wrapper sets the new seed range.
