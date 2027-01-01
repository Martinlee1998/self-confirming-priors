# Data and code for the first revision (v1.2.0)

For the fixed-width experiments and the expanded graph tests, use the [v1.3.0 guide](../code/r2/README.md). This index keeps the figure and table numbering of v1.2.0. It distinguishes experimental banks from plotting filenames and gives the available offline check for each result. Commands run from the repository root; none below executes a policy or contacts an LLM provider.

The [v1.5.0 guide](../code/r2/interventions/README.md) maps challenge timing and caps to `five/timing`, the frozen eligibility and ranking tests to `native22/channels` and `native22/request2`, and deployment on independent controllers to `native22/transfer` and `native22/edge` in the supplementary records.

## Included records and figures

| First revision | Bank or record | Data and source | Command and scope |
| --- | --- | --- | --- |
| Figure 4; Tables 3 and A.6 | Study 1; four historical controllers, streams 0/1 | [study1.tar.gz](../data/raw/study1.tar.gz), [study1.json](../data/summaries/study1.json); [original reducer](../analysis/reproduce.py), [figs_a.py](../code/figures_src/figs_a.py) | `python analysis/reproduce.py` checks the original contrasts. `python code/run.py figures` plots retained inputs. |
| Figures 5–7; Tables 3 and B.1–B.5 | Studies 2/3; streams 0/1 | [study2.tar.gz](../data/raw/study2.tar.gz), [study3.tar.gz](../data/raw/study3.tar.gz), [summaries](../data/summaries/); [original reducer](../analysis/reproduce.py), [figure source](../code/figures_src/) | Original reducer for behavioral contrasts; `figures` for retained plots. This is not a fresh recalculation of every appendix bootstrap. |
| Figure 8; Tables 4 and B.6–B.7 | Study 4, P1/P2; streams 0/1 | [study4.tar.gz](../data/raw/study4.tar.gz), [summaries](../data/summaries/); [original reducer](../analysis/reproduce.py), [figs_b.py](../code/figures_src/figs_b.py) | `python analysis/reproduce.py`; `python code/run.py figures`. |
| Figure 10; Tables 4–5 and D.1 | Study 5 and five-achievement scheduler queries | [study5.tar.gz](../data/raw/study5.tar.gz), [LLM projection records](../data/llm/); [original reducer](../analysis/reproduce.py), [figs_b.py](../code/figures_src/figs_b.py) | Original reducer checks contrasts and projection; `python code/run.py study5 check-projection --output-root outputs/study5` checks scheduler projection; `figures` plots retained decisions. |
| Figure C.1; historical comparator analyses | Original selector banks and Study 4/SEA-A banks, kept separate | [comparator data guide](../data/README.md#comparators), [comparison summaries](../data/comparisons/); [original reducer](../analysis/reproduce.py), [figs_b.py](../code/figures_src/figs_b.py) | `python analysis/reproduce.py` rebuilds comparator analyses; `figures` also writes historical `fig8_baseline_comparison.pdf`. That plot is not final Figure 9. |
| Figure 9 | MC20; matched starts, streams 301/302 | [plot summary](results/round3/matched_figure_summary.json), [independent audit](results/round3/matched_independent_root.json); [portable generator](../code/figures_src/matched_comparison.py), [archived generator](code/round3/048_matched_comparison.py) | `python code/run.py matched-figure` plots the saved summary. `--suite round3` below rebuilds matched results from archive records. |
| Table 6 | DT17 and exploratory DT17-short; reused Study 4 maps, new trajectories | [DT17 results](results/original_revision/r3_final_analysis.json), [exploratory interval units](final/uncertainty/dtc_exploratory_uncertainty.json); [source index](code/original_revision/CODE_INDEX.json) | `python revision/final/reproduce.py` checks saved interval units; raw records and original programs are in the `original_revision` archive. No unified DT17 raw reducer is exposed here. |
| Table 7 | ES17; streams 171–174 | [table7_uncertainty.json](final/uncertainty/table7_uncertainty.json), [bank reconciliation](final/uncertainty/bank_reconciliation.json); [final reducer](final/reproduce.py), [source index](code/original_revision/CODE_INDEX.json) | `python revision/final/reproduce.py` checks exact controller intervals from saved units. ES17 is not G18. |
| Table A.7; controller/acquisition sensitivity | Training comparisons and G18 streams 181–184 | [course_pairs.json](results/extension/course_pairs.json), [G18 bank reconciliation](final/uncertainty/bank_reconciliation.json); [extension source index](code/extension/CODE_INDEX.json) | Final reducer checks the included G18 interval units. Other panels use the extension archive's programs and README; there is no all-panels wrapper. |
| Table B.9A | A20/E20; N20/V20 proposal cohorts; fixed-width numerical control | [A/E corrected summaries](results/ae_corrected/), [proposal units](final/uncertainty/b9a_proposal_uncertainty.json), [paired-map units](final/uncertainty/b9a_paired_map_uncertainty.json); [source index](code/ae_corrected/CODE_INDEX.json) | `--suite ae` below rebuilds corrected results. `python revision/final/reproduce.py --bootstrap` repeats proposal/map bootstraps from saved units. |
| Table B.9B | B20; enriched controllers, corpus controls, continuations | [B corrected summary](results/b_corrected/B_control_summary_independent.json), [fit units and requests](final/uncertainty/b9b_fit_uncertainty_and_requests.json); [source index](code/b_corrected/CODE_INDEX.json) | `--suite b` below; final reducer checks fit intervals and saved placement counts. |
| Supplementary Table S1 | CS20; five branching graphs, streams 0/1 | [complex_independent.json](final/inputs/complex_independent.json), [independent audit](results/round3/complex_structures_root.json); [final reducer](final/reproduce.py), [round-three source index](code/round3/CODE_INDEX.json) | `python revision/final/reproduce.py` recomputes the 15 rows from saved aggregates, not raw trajectories. |
| Supplementary Table S2 | C20; seven primary actors and four corpus controls | [c_complete_results.json](final/inputs/c_complete_results.json), [C audit](results/bc_original/C_independent_final.json); [final reducer](final/reproduce.py), [source index](code/bc_original/CODE_INDEX.json) | Final reducer recomputes the table from saved aggregates. `--suite c` below reduces request-timing/development records. The 192-action endpoint is a prefix of the same 1,024-action trial. |
| Timeout-window results | DT20; streams 401/402, four PPO and two imitation fits | [D summaries](results/d_timeout/), [DTC interval units](final/uncertainty/dtc_uncertainty.json); [source index](code/d_timeout/CODE_INDEX.json) | `--suite d` below audits raw timeout endpoints; final reducer checks saved controller intervals. DT20 is separate from DT17. |
| Ordinary/symmetric/uniform recheck | SU17; reused Study 2 maps, new trajectories | [snu_uncertainty.json](final/uncertainty/snu_uncertainty.json); [source index](code/original_revision/CODE_INDEX.json) | Final reducer checks saved controller intervals. Reusing maps does not make these the original Study 2 trajectories. |
| Mechanism census | Study 4 P1, C1/C3; all 160 included worlds | [v15_raw](final/inputs/v15_raw/); [final reducer](final/reproduce.py) | `python revision/final/reproduce.py` repeats the census from world records. The scheduling sequence is descriptive, not an isolated causal intervention. |
| Table E.1 and LLM-call accounting | Seven API stages; 49 calls, including rejected replies | [call_registry.json](final/llm/call_registry.json), [prompts](final/llm/prompts/), [responses](final/llm/responses/); [final reducer](final/reproduce.py) | Final reducer checks all 98 prompt/response links. The local Qwen instrument is separate from the API cohorts. |
| Table F.1 | Two annotations over 462 ordered pairs | [annotations](../data/annotations/); [original reducer](../analysis/reproduce.py) | `python analysis/reproduce.py` checks pair coverage and agreement counts. |

Figures 1–3 and Tables 1–2 are explanatory material; this repository does not include editable generators for them. Tables A.1–A.5 describe banks, starts, training, architecture, and units rather than new outcome reductions. The [data guide](../data/README.md), [code guide](../code/README.md), and archived source indices document the corresponding implementation.

Table B.8 contains historical scripted updater contrasts and stable-enumeration rechecks. Their sources are indexed under [original_revision](code/original_revision/CODE_INDEX.json) and [extension](code/extension/CODE_INDEX.json); no single public command rebuilds the complete table. The native-graph NT20/NC20, omission, and branching records are indexed under [round3](code/round3/CODE_INDEX.json), with [compact audits](results/round3/). The `round3` wrapper covers matched comparisons and natural omission only.

## Archive commands

Download the four current incremental archives and run A/E, B, C and D together:

```sh
python revision/download_assets.py
python revision/reproduce.py --assets-dir ../release_assets --work-dir ../reproduction_revision --suite all
```

For one suite, replace `all` with `ae`, `b`, `c`, or `d` and choose a fresh work directory. MC20 and selected round-two replay are separate:

```sh
python revision/download_assets.py --asset round3 --asset round2
python revision/reproduce.py --assets-dir ../release_assets --work-dir ../reproduction_round3 --suite round3
python revision/reproduce.py --assets-dir ../release_assets --work-dir ../reproduction_round2 --suite round2
```

The [download table](README.md#download-the-evidence-archives) links all nine ZIPs. [assets.json](assets.json) records their sizes, hashes, and summary locations. Each `code/<asset-id>/CODE_INDEX.json` maps a numbered source snapshot to its original archive path. Run archive programs in their extracted layouts; the snapshots are for inspection.

## Dependencies and limits

Original reductions, archive reductions, and basic final checks use Python 3.10+ and the standard library. [Repository checks](../scripts/check_repository.py) use Python 3.11+ and [NumPy](../code/requirements-checks.txt); the separate Study 5 `check-projection` entry point also needs NumPy. Optional sampled bootstraps use [requirements-bootstrap.txt](final/requirements-bootstrap.txt); plotting uses [requirements-figures.txt](../code/requirements-figures.txt). Rollouts have separate environment and checkpoint requirements in the [code guide](../code/README.md#acquisition-and-evaluation).

There is no single command that reproduces every manuscript object. `--suite all` means A/E, B, C and D only. Plotting a saved summary, checking resampling units, reducing raw records, and generating new trajectories are different operations. Historical filenames, raw fields, and archived sources are preserved rather than renumbered to match the final paper.
