# Additional controller fits and frozen-graph tests

From the repository root use Bash, Python 3.10+ and NumPy. The recorded episodes
are enough to reproduce the estimates. No GPU, training or new model queries
are needed for the analyses below. Keep Python assertions enabled.

## Recompute from records

```bash
set -e
p=code/r2/replication
b=$p/teacher_coverage_extension
z=../release_assets
d=outputs/repl
a=outputs/repl_analysis
python revision/download_assets.py --asset crossed_records --asset stage_records --asset opening_records --asset imitation_records
python revision/download_assets.py --asset five_records --asset native_records --asset lookahead --asset ae_corrected
for name in Crossed_validation Training_stages Opening_switch Imitation_records; do
  python -m zipfile -e "$z/$name.zip" "$d"
done
python -B "$p/reduce_cross.py" "$d/panel" --out "$a/crossed"
python -B "$p/reduce_stages.py" --root "$d/stages" --out "$a/stages"
python -B "$p/reduce_opening.py" --assets "$z" --root "$d/opening" --out "$a/opening"
python -B "$p/recipe_audit/audit.py" --cross "$d/panel" --out "$a/recipes/new"
python -B "$p/recipe_audit/audit.py" --ae "$z/Incremental_AE_numerical_control_20261120.zip" --native "$z/Native22_records.zip" --out "$a/recipes/original"
python -B "$p/prefix_mechanism.py" data/raw/study1.tar.gz "$z/Five_target_records.zip"
python -B "$b/reduce_bc.py" --five code/r2/five --root "$d/results" --out "$a/five"
python -B "$b/verify_depth.py" --root "$d/results" --out "$a/five"
python -B "$b/ordered_hits.py" --root "$d/results" --out "$a/five"
```

- [Crossed banks](native_plan.md): `crossed.json` gives G minus ES, by fit
  and by acquisition/test bank, on nine fixed proposals. The eight fits share
  teacher data. Fixed graphs are tested once per fit, proposal and test map;
  their scores are reused across acquisition banks.
- [Training stages](stages_plan.md): `stage_summary.json` pairs 4,000 and
  20,000 updates on four full-corpus paths. Its `change` is the change in
  G minus ES within path, not a contrast between independent groups.
  The [recipe audit](recipe_audit/README.md) counts direct prerequisites in
  the challenge logs. The scheduler does not receive these classifications.
- [Opening switch](opening_plan.md): `effects.json` reports separate banks.
  E keeps the learned graph; R restores scores on newly activated edges
  contradicted by recorded orders. Other scores stay as learned. The first
  letter applies to the first request, the second to the rest of the episode.
- [Five targets](five_plan.md): the prefix script prints Study 1 counts
  and the early P2 comparison for the earlier PPO controllers. For the four
  new imitation fits, `full_BC4.json` and `depth_BC4.json` report paired
  progress, depth and graph repairs. `ordered_hits_BC4.csv` follows each
  focal request through the command window and the entire episode.
  `both_without_focal` counts ordered hits in episodes with no focal request.

## Repeat the rollouts

Use Linux or WSL with CUDA, Python 3.10 and the [rollout dependencies](../../requirements-rollout.txt).
The recorded runs used PyTorch 2.13.0+cu130, RTX 5080 for the native panels
and RTX 4080 Laptop for the five-target panel. Keep inference width 32.
The native crossed runs first replay six archived controls. The opening
reducer checks the original matched controls. Use a fresh output directory
for each new run. For a short test add `--smoke` and give it a separate
`--out` directory.

Use the variables and archives above. The new weights supply eight native
controllers, the four early full-corpus checkpoints and four five-target
policies. The late checkpoints come from v1.3.0. No retraining is needed.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python revision/download_assets.py --asset replication_weights --asset native_weights
for name in Replication_weights Frozen_native_controllers; do
  python -m zipfile -e "$z/$name.zip" "$d"
done
AE=outputs/ae_control
python -m zipfile -e "$z/Incremental_AE_numerical_control_20261120.zip" "$AE"
k=code/r2/native22
r=outputs/repl_rerun
python -B "$p/opening_inputs.py" --assets "$z" --out "$r/inputs"
for f in {41101003..41101010}; do
  python -B "$p/cross22.py" --ae "$AE" --kernel "$k/native22.py" --fit "$f" --fits "$d/fits" --out "$r/panel/$f"
done
for f in {42110001..42110004}; do
  for t in 4000 20000; do
    python -B "$p/stage22.py" --ae "$AE" --kernel "$k/native22.py" --fit "$f" --stage "$t" --fits "$d" --out "$r/stages/$t/$f"
  done
  python -B "$p/opening22.py" --ae "$AE" --kernel "$k" --inputs "$r/inputs/$f.json" --checkpoint "$d/enriched_$f/checkpoint_20000.pt" --out "$r/opening/$f"
done
python revision/download_assets.py --asset round3 --asset d_timeout
python -B code/r2/five/prepare.py --runtime "$r/runtime"
for f in {29001103..29001106}; do
  python -B "$b/evaluate_bc.py" --runtime "$r/runtime" --five code/r2/five --models "$d/models" --seed "$f" --out "$r/results"
done
```

Repeat the reduction commands with `d=outputs/repl_rerun` and
`a=outputs/rerun_analysis`. The independent five-target depth check
validates the original device and Torch version as well as the maps.
Use `reduce_bc.py` for new runs on different hardware.

## Refit on the archived demonstrations

These commands assume the rollout setup above, with `d=outputs/repl`.
Use the native rollout environment and the original AE training function
on Linux with CPUs 0–3 available. The new fits go to a separate directory.

```bash
python revision/download_assets.py --asset demonstrations
python -m zipfile -e "$z/Replication_demonstrations.zip" "$d"
for f in {41101003..41101010}; do
  python -B "$p/train22.py" "$AE/dependencies/round2/compute" outputs/refit/native "$f" --corpus "$d/native/corpus"
done
```

Pass `--fits outputs/refit/native` to `cross22.py` to evaluate those
checkpoints in new output directories. For the five-target training runtime
and initialization check see [the imitation guide](teacher_coverage_extension/RUN.md).
