# Crafter replication and rule comparisons

The five-target runs separate a change in numerical execution from a change in the selector. The 22-target runs test a delayed first challenge, edit frozen graphs and change how the scheduler chooses among available targets. No training or LLM calls are required.

For fixed-history substitutions, per-world challenge limits and transfer to new controllers, see the [v1.5.0 guide](interventions/README.md).

For the additional policies, crossed map banks, challenge audit and opening switch, see the [v1.4.0 replication guide](replication/README.md). The commands below refer to the original panels.

## Frozen controllers and recorded episodes

Download the ZIPs from [v1.3.0](https://github.com/Martinlee1998/self-confirming-priors/releases/tag/v1.3.0) into `../release_assets` relative to the repository root. From the repository root, `python revision/download_assets.py --r2` downloads and verifies all seven archives. For just the six five-target policies, use `python revision/download_assets.py --asset five_weights`. The optional `--list` flag prints archive IDs and sizes.

To test policy inference without training or loading optimizer state:

```bash
python -B code/frozen_five.py --archive ../release_assets/Frozen_five_controllers.zip --directory outputs/weights/five --check
python -B code/frozen_native.py --archive ../release_assets/Frozen_native_controllers.zip
python -B code/frozen_sensitivity.py --list
python -B code/frozen_sensitivity.py --archive ../release_assets/Frozen_sensitivity_controllers.zip --check
```

The first two packages contain the six five-target and 14 native checkpoints. The third contains 22 checkpoints for the additional training comparisons. Its index distinguishes training stages, teacher data, course order and initialization. For full rollouts, the v1.2.0 archives below also supply code, inputs and control trajectories.

For CPU analysis of the five-target records, extract `Five_target_records.zip` at the repository root. Then follow [the analysis guide](five/ANALYSIS.md). Native records have different extraction paths; see below.

To compare the two deeper reversals directly from the ZIP, run:

```bash
python -B code/r2/five/deep_swap_progress.py ../release_assets/Five_target_records.zip
```

For each reversal, the script pairs the correct order (O) with the fixed reversed order (F) on 800 tests. The same 200 maps are reused across four PPO fits. `R_changed` counts pairs with different progress; `Mean_R(O-F)` uses the unrounded scores.

## Five targets

Start in the repository root under Linux or WSL with a CUDA device and the [rollout dependencies](../requirements-rollout.txt). The experiments used Python 3.10, PyTorch 2.13.0+cu130 and one numerical thread per worker. Keep the v1.2.0 ZIPs in a sibling directory, `../release_assets`.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python revision/download_assets.py --asset round3 --asset d_timeout
python code/r2/five/prepare.py
python -B code/r2/five/test_rules.py
python -B code/r2/five/five.py --suite study4 --actor 2026081911 --workers 2 --eval-width 1 --out outputs/r2/results --smoke
```

Preparation installs the frozen policies and the original dependency tree in a **new** `outputs/five_runtime/` directory. Run it once. For a different location pass `--runtime PATH` and set `MEND_EXPERIMENT_ROOT` to that absolute path before the next command. The smoke test uses a short, separate input bank.

For complete panels use the following commands from the repository root. The inner width of both the network and the action softmax is 32, including the final padded batch. `--eval-width` controls how many evaluation maps enter a job, not that numerical width. A partial job can resume in the same location with matching scripts, weights and runtime.

```bash
set -e
five=code/r2/five
out=outputs/r2
ppo="2026081911 2026081912 2026081913 2026081914"
for fit in $ppo; do
  for study in study2 study4; do
    python -B "$five/five.py" --suite "$study" --actor "$fit" --workers 4 --eval-width 2 --out "$out/results"
    python -B "$five/width_probe.py" --suite "$study" --actor "$fit" --workers 4 --reference-root "$out/results/formal" --out "$out/width1"
  done
  for study in study1 study3 study5; do
    python -B "$five/historical.py" --suite "$study" --actor "$fit" --workers 4 --eval-width 3 --release . --out "$out/results"
  done
done
for fit in $ppo 29001101 29001102; do
  python -B "$five/five.py" --suite full --actor "$fit" --workers 4 --eval-width 2 --out "$out/results"
done
```

Use a single device for each width pair. The primary five-target panels use an RTX 4080 Laptop GPU. A separate RTX 5080 run exhibited row-dependent inverse-CDF choices on a small number of identical decision histories. Keep that comparison separate. The width probe checks the fresh reference run's script and model metadata before rollout. Do not point it at a historical archive. The two imitation policies enter only the depth and timing comparison.

To analyze these runs without loading Torch:

```bash
python -B code/r2/five/archive_audit.py --release . --out outputs/r2/analysis
for study in study1 study2 study3 study4 study5 full; do
  python -B code/r2/five/reduce_five.py --suite "$study" --release . --root outputs/r2/results/formal --out outputs/r2/analysis
done
for study in study2 study4; do
  python -B code/r2/five/reduce_width.py --suite "$study" --reference outputs/r2/results/formal --root outputs/r2/width1/formal --out outputs/r2/analysis
done
python -B code/r2/five/prefix_diagnostic.py --root outputs/r2/results/formal/full --out outputs/r2/analysis/prefix.csv
```

For saved records in `code/r2/five/`, use the defaults in [the analysis guide](five/ANALYSIS.md). It defines the estimands, controller groups, draws and files. The single-blocker score in the portable selector uses the exact closed form also for empty support. The original runs evaluated that branch directly; `test_rules.py` checks the two calculations, including cyclic graphs.

### Comparing numerical execution

Extract both `Five_target_records.zip` and `Five_target_platform_check.zip` at the repository root. These use separate subdirectories. From the root run:

```bash
python -B code/r2/five/compare_panels.py --primary code/r2/five/results/formal/full --comparison code/r2/five/platform/formal/full --out platform_comparison.json
```

This pairs every episode of the primary panel with the earlier platform run. Both used 32-row inference. The checkpoint containers, device, map grouping and implementation of the single-blocker score differ. The [weight map](five/weights_map.json) links training and inference containers by actor. All 74 tensors per controller agree exactly. The comparator counts first divergences on common histories, grouping pairs on reused maps. Use the primary panel, not a pooled estimate.

After running the five-target preparation above and unpacking the platform check, `python -B code/r2/five/probe_rows.py` runs a CUDA diagnostic. It replays the five observed common-prefix splits, placing the same input sequence in every batch row. Each output gives the sampled uniform, CDF range and actions across the 32 positions. A split need not recur on a different device.

## All 22 achievements

To analyze saved runs, extract `Native22_records.zip` to `outputs/r2/` and keep the two v1.2.0 numerical-control ZIPs in `../release_assets/`.

```bash
python revision/download_assets.py --asset ae_corrected --asset b_corrected
python -B code/r2/native22/reduce22.py --records outputs/r2/native22 --edges outputs/r2/edge_audit/intervention_edges.json --evidence ../release_assets --out outputs/r2/analysis
python -B code/r2/native22/placement_breakdown.py outputs/r2/analysis
python -B code/r2/native22/check22.py --results outputs/r2/analysis --independent outputs/r2/edge_audit/native22_independent.json
python -B code/r2/native22/reduce_x.py --native ../release_assets/Native22_records.zip --x ../release_assets/Lookahead_records.zip --out outputs/r2/analysis/paired_check.json
```

`placement_breakdown.py` reports G minus fixed coverage by controller and proposal in each cohort. It groups placement counts by whether the unedited graph required stone before placement. For each group it reports successes on matched maps before editing, after resetting the stone score and after resetting all four incoming placement scores.

The [witness reconstruction](edge_audit/reproduction.md) uses separate archived trajectories to test proposed orders. Its larger input set is not needed for these reductions.

The last reduction reads both ZIPs directly. It compares one-step scheduling with and without newly activated, independently falsified edges in the same learned graphs. To regenerate the edited trajectories, first extract the native records as above. Set `AE` and `B` to the **extracted** numerical-control directories as described in the [native rollout guide](native22/portable/README.md). From the repository root run:

```bash
for fit in 42110001 42110002 42110003 42110004; do
  python -B code/r2/native22/run_x.py --ae "$AE" --b "$B" --fit "$fit" --native outputs/r2/native22 --edges outputs/r2/edge_audit/intervention_edges.json --out outputs/r2/lookahead_rerun
done
```

The [native rollout guide](native22/portable/README.md) lists the inputs, smoke test, controller IDs, graph interventions and paired reductions. The [edge audit](edge_audit/physical_proofs.md) distinguishes reversible orders witnessed in separate trajectories from physical prerequisites.
