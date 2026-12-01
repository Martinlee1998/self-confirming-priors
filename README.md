# Self-confirming priors

Research code and data for *Self-Confirming Errors in LLM-Derived Priors for Reinforcement Learning in Open-Ended Games*.

**Code and data: Yanqi Li.**

A scheduler that mistakes an optional tool for a prerequisite may never request the goal that would expose its mistake. MEND studies this problem in Crafter by separating two roles: a frozen controller acts on a requested goal, and a scheduler updates its graph from the order in which achievements occur. The key question is not just whether a graph changes, but whether the change helps the controller on new worlds.

## Original five studies

The [study map and data](data/README.md) cover target order, natural repair, order-informed exposure, frontier evidence seeking and a five-achievement projection of a language-model prior. The [implementation](code/README.md) includes the graph updates, target selection rules, frozen-policy runners and figure scripts. The [figure directory](figures/README.md) contains three selected figures.

To reproduce the original results from a local checkout, run this command at the repository root with Python 3.10 or later:

```sh
python analysis/reproduce.py
```

It verifies and unpacks the seven data archives included in the Git tree, reconstructs the five studies and comparator analyses, and checks the retained language-model projection. Results go to `outputs/reproduction/`. Only the Python standard library is needed; no game or model is run. Use `--unpack-only` to verify and extract the records without running the analyses.

## Revision experiments

The [revision guide](revision/README.md) maps the later experiments to their data: acquisition rules and training curricula, actual 22-achievement language-model proposals, missing or overlapping prerequisites, request timing, and timeout-triggered challenges. Compact results and Python source snapshots are included in Git. The larger trajectory and weight archives are separate release assets, listed in [the archive inventory](revision/assets.json); they must be obtained separately from the authors.

For Table B.9, use the numerical-control archives: A/E for the proposal cohorts and B for controller competence. These fixed-width evaluations replace the earlier estimates on the same maps. Request-order (C) and timeout (D) results use their original records. The revision guide gives the offline commands and the requirements for optional policy execution.

The [final-revision records](revision/final/README.md) add the nine uncertainty/bank summaries, complete 49-call registry, 160-world mechanism census, and data for supplementary Tables S1/S2. Check these included records without separate assets using `python revision/final/reproduce.py`. The guide distinguishes recomputation from saved aggregates/resampling units from raw-trajectory reproduction.

## Citation and attribution

Use [CITATION.cff](CITATION.cff) to cite the code and data. [Third-party notices](THIRD_PARTY_NOTICES.md) credit the Crafter material used in the historical prompts.
