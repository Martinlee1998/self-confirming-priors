# Self-confirming priors

Research code and data for *Self-Confirming Errors in LLM-Derived Priors for Reinforcement Learning in Crafter*.

Code author: Yanqi Li.

A scheduler that mistakes an optional tool for a prerequisite may never request the goal that would expose its mistake. MEND studies this problem in Crafter by separating two roles: a frozen controller acts on a requested goal, and a scheduler updates its graph from achievement order. The experiments test whether a repaired graph improves behavior on new worlds.

## Quickstart

With Git and Python 3.10 or later:

```sh
git clone https://github.com/Martinlee1998/self-confirming-priors.git
cd self-confirming-priors
python analysis/reproduce.py
python revision/final/reproduce.py
```

Both commands use only the Python standard library. The first verifies and unpacks the seven included data archives, recomputes the original five-study contrasts and comparator analyses, and checks the retained LLM projection and annotations. Results go to `outputs/reproduction/`; `--unpack-only` verifies and extracts the records without analysis. The second checks the final-revision records, including the 49-call registry, supplementary Tables S1/S2, the 160-world mechanism census, and exact controller-cluster intervals. It prints a JSON report without changing its inputs.

These are offline analyses of saved records: they do not run Crafter, train policies, or make model-provider calls. The final checks use saved aggregates and resampling units; they do not reconstruct every quantity from raw trajectories.

For the repository's offline test suite, use Python 3.11 or later:

```sh
python -m pip install -r code/requirements-checks.txt
python scripts/check_repository.py
```

## Find a result

For the effects of the first request, subsequent challenges and the cap per world, see the [timing and scheduling guide](code/r2/interventions/README.md). It also covers the eligibility and ranking tests on 22 achievements, graph transfer and the single-edge experiment.

For the fixed-width replications, matched selectors, deeper reversals and 22-target graph interventions, start with the [rollout and analysis guide](code/r2/README.md). The original analyses below retain the results from their respective experiments.

The [paper-to-code map](revision/PAPER_MAP.md) maps the original and first-revision results to their experimental banks, data, source files, and commands.

- [Original data](data/README.md): five controlled studies, historical comparator banks, LLM prior, and annotations.
- [Experiment code](code/README.md): offline checks, optional policy execution, and figure generators.
- [Revision experiments](revision/README.md): archive downloads and A/E, B, C, D, and round-three reductions.
- [Final-revision records](revision/final/README.md): uncertainty summaries, call accounting, mechanism census, and supplementary tables.
- [Figures](figures/README.md): the final MC20 matched comparison and three historical illustrations.

## Larger evidence archives

The nine ZIP archives are downloadable from [Release v1.2.0](https://github.com/Martinlee1998/self-confirming-priors/releases/tag/v1.2.0). The [revision guide](revision/README.md#download-the-evidence-archives) gives direct links and identifies which archive supports each comparison. File sizes and SHA-256 hashes are recorded in [revision/assets.json](revision/assets.json).

For the final A/E and B estimates, use the **numerical-control** archives. C request-order and D timeout results use their original records. `revision/reproduce.py --suite all` runs only A/E, B, C, and D; MC20 (`--suite round3`) and the final-record checks above are separate.

**Challenge timing and transfer.** [Release v1.5.0](https://github.com/Martinlee1998/self-confirming-priors/releases/tag/v1.5.0) includes four archives of trajectories and one archive of inference weights. Four new five-target policies share a demonstration set; eight new 22-target policies act on the same 16 graph pairs. The [commands](code/r2/interventions/README.md) distinguish fixed-history replays from new rounds of acquisition.

**Replication across trained policies.** [Release v1.4.0](https://github.com/Martinlee1998/self-confirming-priors/releases/tag/v1.4.0) adds four five-target and eight 22-target fits, intermediate checkpoints on four existing training paths, teacher demonstrations and 350,336 episode records. The [replication guide](code/r2/replication/README.md) covers paired map banks, direct prerequisites, training stages and the first-versus-later request intervention. The new comparisons keep the earlier cohorts separate.

**Frozen controllers.** [Release v1.3.0](https://github.com/Martinlee1998/self-confirming-priors/releases/tag/v1.3.0) provides compact inference weights for the six main five-target controllers, 14 native checkpoints and 22 training-sensitivity checkpoints, plus saved evaluation records. See the [loading and reproduction commands](code/r2/README.md). Training stages of the same policy are not independent replicates. The [full v1.2.0 archives](code/README.md#acquisition-and-evaluation) retain the source training and evaluation records.

## Citation and licenses

Use [CITATION.cff](CITATION.cff) to cite this repository. Original code and documentation are covered by the [MIT License](LICENSE); original research data are covered by [CC BY 4.0](DATA_LICENSE.md). Third-party material retains its own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
