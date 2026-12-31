# Four independent ABCDE imitation fits

Training and evaluation use different environments on Linux or WSL. For the historical initialization check and training, use Python 3.10, PyTorch 2.5.1+cu121 and NumPy 2.2.6. Run from the repository root after [preparing the runtime and extracting the demonstrations](../README.md).

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
FIVE=code/r2/five
RUNTIME=outputs/repl_rerun/runtime
CORPUS=outputs/repl/five/corpus.npz
b=code/r2/replication/teacher_coverage_extension
out=outputs/refit/five
python -B "$b/train_bc.py" --runtime "$RUNTIME" --corpus "$CORPUS" --check
for seed in 29001103 29001104 29001105 29001106; do
  python -Bu "$b/train_bc.py" --runtime "$RUNTIME" --corpus "$CORPUS" --seed "$seed" --out "$out/models"
done
```

The CPU check reconstructs the first historical initialization and sample plan. Training uses the same recurrent policy factory, 512 maps, 21,143 real teacher actions and 4,000 Adam updates with two 128-action spans per update. Each new seed determines its own initialization and sampling schedule. Every span replays the preceding episode context without gradients. The model resets at actual boundaries. Repeating a training command resumes the same fit from the latest 250-update boundary.

For evaluation, switch to the original R2 rollout environment (Python 3.10, PyTorch 2.13.0+cu130, NumPy 1.23.5, Crafter 1.8.3). Only `behavior_weights.pt` and `complete.json` are needed in each `models/<seed>_strong/` directory. Keep both Python scripts together. Run all fits on the same evaluation device as the original R2 panel. Add `--smoke` for a separate short check.

```bash
for seed in 29001103 29001104 29001105 29001106; do
  python -Bu "$b/evaluate_bc.py" --runtime "$RUNTIME" --five "$FIVE" --models "$out/models" --seed "$seed" --out "$out/results"
done
python -B "$b/reduce_bc.py" --five "$FIVE" --root "$out/results" --out "$out/analysis"
python -B "$b/ordered_hits.py" --root "$out/results" --out "$out/analysis"
```

The full panel retains P1, P2, CD and DE on streams 301 and 302. CD and DE reuse P2 starts. For each fit, prior and stream, N, ES, G, Delay2 and Delay3 acquire on 40 maps. Frozen evaluation adds O and F and uses 100 test maps per stream. Width is 32 for both the policy and softmax; two test maps enter each batch of jobs. The reducer writes `full_BC4_runs.csv` and `full_BC4.json`. It pairs scores by map, averages streams within each fit and computes descriptive 95% intervals from all 256 ordered resamples of the four fits. The two original imitation fits and the PPO panel remain separate.
