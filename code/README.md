# Experiment code

Author: Yanqi Li

The implementation contains the five controlled Crafter studies, comparator rules, and figure generators. Archived labels and random-number streams are retained. The [paper map](../revision/PAPER_MAP.md) relates the final paper to the data and source; historical figure filenames do not always match final numbering.

## Offline checks

Run commands from the repository root. The original-data analysis and basic final-record checks need only Python 3.10+:

```sh
python analysis/reproduce.py
python revision/final/reproduce.py
```

The code tests additionally need NumPy. With Python 3.11+:

```sh
python -m pip install -r code/requirements-checks.txt
python scripts/check_repository.py
```

The individual entry points are:

```bash
python code/run.py --help
python code/run.py comparison schema-test
python code/run.py study5 check-projection --output-root outputs/study5
python -m unittest discover -s code/tests -v
python -m unittest discover -s revision/final -p "test_*.py"
```

These checks need no Crafter installation, Torch, controller checkpoints, training, or LLM requests. Optional proposal/map bootstraps have their own instructions in [revision/final/README.md](../revision/final/README.md).

## Acquisition and evaluation

The experiment names are `study1`, `study2`, `study3`, `study4-p1`, `study4-p2`, `study5`, `sea-a`, `selectors`, and `comparison`. Each runner exposes its arguments through `--help`, for example `python code/run.py study2 --help`.

Acquisition and evaluation need Crafter and the four original final controller checkpoints, available on request. Place them at:

```text
checkpoints/controller_2026081911/ppo_latest.pt
checkpoints/controller_2026081912/ppo_latest.pt
checkpoints/controller_2026081913/ppo_latest.pt
checkpoints/controller_2026081914/ppo_latest.pt
```

Set `PC3_CHECKPOINT_DIR` to use another checkpoint directory. Study 1 accepts checkpoints explicitly with `--checkpoint` and additionally needs the retained 100-world list through `--worlds-json`. Only load checkpoints from a trusted source.

[requirements-rollout.txt](requirements-rollout.txt) records the observed Ubuntu runtime, not a lock of the original training environment. Install it in a separate environment from the offline checks and plotting dependencies. Select a Torch build compatible with the execution device; the observed build was `2.13.0+cu130`, while the requirements file pins the package version without a build index. This original-study entry point does not provide training launchers or API clients; revision source snapshots are documented separately in the [revision guide](../revision/README.md).

## Figures

In a plotting environment:

```bash
python -m pip install -r code/requirements-figures.txt
python code/run.py figures
python code/run.py matched-figure
```

`figures` writes the historical `fig3`–`fig10` PDFs to `code/generated_figures/` from retained plotting inputs. It does not recompute the underlying experiments. The final-paper numbering is:

| Historical output | Final paper |
| --- | --- |
| `fig3_order_sensitivity.pdf` | Figure 4 |
| `fig4_natural_recovery.pdf` | Figure 5 |
| `fig5_evidence_pathway.pdf` | Figure 6 |
| `fig6_uncertainty_hierarchy.pdf` | Figure 7 |
| `fig7_evidence_seeking.pdf` | Figure 8 |
| `fig8_baseline_comparison.pdf` | Historical comparator banks; not final Figure 9 |
| `fig9_selector_audit.pdf` | Figure C.1 |
| `fig10_reachable_decisions.pdf` | Figure 10 |

`matched-figure` generates final Figure 9 from the MC20 summary (streams 301/302), saving `code/generated_figures/fig9_matched_comparison.pdf`. The included copy is [figures/matched_comparison.pdf](../figures/matched_comparison.pdf). Neither command overwrites the included PDFs. Editable generators for the final paper's conceptual Figures 1–3 are not included.

## Record labels

Study 2 uses `U` for the paper's ordinary-acquisition condition `N` and `D` for symmetric condition `S`; Study 3 uses `E` for order-informed exposure `X`. Study 5 uses `L5_0`, `L5_N`, and `L5_ES` for the initial, ordinarily acquired, and evidence-seeking language priors. The selector records use `R`, `UQ`, and `ES` for Random, Uncertainty, and DI.

The deterministic Crafter patch is retained byte-for-byte. Its `.gitattributes` rule preserves the module fingerprint across operating systems.
