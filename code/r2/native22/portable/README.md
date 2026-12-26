# Native 22-target rollouts

Run from the directory containing `native22.py`. Use Python 3.10 on Linux or WSL
with CUDA, PyTorch 2.13.0+cu130, NumPy 1.23.5, Crafter 1.8.3, Pillow 10.0.1,
ruamel.yaml 0.17.40 and opensimplex 0.4.5.1. The workers use Linux fork.
No model-provider access or training is needed.

Extract the two [v1.2.0 numerical-control ZIPs](https://github.com/Martinlee1998/self-confirming-priors/releases/tag/v1.2.0)
in separate directories. Set `AE` to the root of
`Incremental_AE_numerical_control_20261120.zip` (contains `type_increment/`),
`B` to the root of `Incremental_B_numerical_control_20261120.zip` (contains
`runtime/`), and `EDGES` to the R2 file `edge_audit/intervention_edges.json`.
Do not use the earlier, variable-width evidence ZIPs.

The adapter loads the archived environment, graph and fixed-width actor
implementations from AE, and binds the R2 selector and experiment functions
from the adjacent Python sources. It reads released contracts, checkpoint
members and archive manifests directly. B uses the unprojected A Pro 2
proposal, checked against B's original graph. The extra R2 edge list is
needed only for I and Q.

## Small test

```sh
python -B portable/run22.py --ae "$AE" --b "$B" --panel I --fit 42110001 \
  --edges "$EDGES" --workers 1 --smoke --out smoke/I_42110001
```

Each output must be a new directory below `native22/`. Archived controls
are compared first. A/E/B smoke tests use the first proposal and stream,
two acquisition worlds and a frozen test at depth two. B/I/Q smoke tests
also evaluate the corresponding graph edits on one map. S tests one map
with three graphs. These tests check wiring, not estimates. Different
GPU/software combinations can give different actions; an archive replay
mismatch stops the run.

## Full evaluation

Remove `--smoke` to run a full fit. The commands below require the R2
runner files `native22.py`, `schedule22.py`, `one_step.py` and `bundle22.py`.

```sh
for panel in A E; do
  for fit in 41101001 41101002; do
    python -B portable/run22.py --ae "$AE" --panel "$panel" --fit "$fit" \
      --out "rerun/${panel}_${fit}" || exit 1
  done
done
for panel in B I S Q; do
  for fit in 42110001 42110002 42110003 42110004; do
    python -B portable/run22.py --ae "$AE" --b "$B" --panel "$panel" --fit "$fit" \
      --edges "$EDGES" --out "rerun/${panel}_${fit}" || exit 1
  done
done
```

* A/E: G with six/nine projected proposals; B: G with the raw Pro 2 graph.
* I: original and learned controls, single-edge, false-edge and soft-only edits.
  In the original records `initialization=raw` names the parent panel, including
  the `soft_only` arm. That arm uses projected scores for all ten optional aids.
  Use `effective_initialization` in the reduced tables to identify the actual
  graph. New runs also include this field on each I record.
* S: one-step unlocking on original, N and ES graphs, with no new acquisition.
* Q: restore all four new placement inputs, with and without false-edge edits.

For paired reduction set `ZIP_DIR` to the directory containing both original
numerical-control ZIPs. This command reads the archived controls in place:

```sh
python -B reduce22.py --records rerun --evidence "$ZIP_DIR" --edges "$EDGES" --out rerun-summary
```

Check `replay.json`, `contract.json`, `complete.json` and `portable.json` in
each job directory. The reducer checks paired resets and uniforms, matched
action prefixes, archived B control trajectories and each edited graph.
