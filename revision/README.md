# First revision experiments (v1.2.0)

See [the v1.3.0 guide](../code/r2/README.md) for the fixed-width replications and additional interventions.

The original five studies ask whether a frozen controller can produce enough evidence to repair a reversed prerequisite. The revision tests how that answer changes with the controller’s training, the timing of a challenge, and the structure of a graph elicited from a language model. Tests of the 22-achievement graphs start from native game resets; the timeout comparison uses the five-achievement chain.

## Reproduce the results

The [paper-to-code map](PAPER_MAP.md) identifies first-revision figures, tables, and experimental banks. The Git tree contains [compact result summaries](results/), [source snapshots](code/), [final-revision records and checks](final/README.md), and an [inventory of the nine evidence archives](assets.json). Larger records and selected weights are in [Release v1.2.0](https://github.com/Martinlee1998/self-confirming-priors/releases/tag/v1.2.0), not the Git tree. Their individual READMEs describe the contents and execution dependencies.

From the repository root:

```sh
python revision/reproduce.py --suite list
python revision/download_assets.py
python revision/reproduce.py --assets-dir ../release_assets --work-dir ../reproduction_revision --suite all
```

The downloader fetches the four archives required by `all` into `../release_assets/` and verifies their sizes and SHA-256 hashes. Use `--dest` to choose another download directory and pass it to the reducer with `--assets-dir`. Existing files must match the manifest; the downloader does not overwrite a mismatched file.

`all` rebuilds only the A/E, B, C and D results from saved records. For a single comparison, use `--suite ae`, `b`, `c`, or `d`. Use a fresh work directory: the runner extracts each archive separately and saves a log for each command under `<suite>/logs/`. The reducer runs offline without training a policy, running Crafter, or contacting a language-model provider. The downloader, unlike the reducer, needs network access.

Final Figure 9 uses the separate MC20 matched-comparator bank, not the historical comparator plot:

```sh
python revision/download_assets.py --asset round3
python revision/reproduce.py --assets-dir ../release_assets --work-dir ../reproduction_round3 --suite round3
```

`round3` rebuilds MC20 matched-comparator and natural-omission summaries. It does not rerun every round-three analysis. `round2` runs the selected offline replay supplied in that archive.

For the final-paper additions already included in Git, run `python revision/final/reproduce.py`. This checks the complete call registry and recomputes supplementary Tables S1/S2, the 160-world mechanism census, and exact controller-cluster intervals. An optional NumPy mode repeats proposal/map bootstraps from saved resampling units. See the [scope and dependency details](final/README.md); the asset runner's `all` option does not include these separate final-record checks.

## Download the evidence archives

The four archives below supply the current A/E, B, C and D reductions. For Table B.9 use the corrected numerical-control estimates, not the earlier A/E or B estimates.

| Question | Evidence ZIP | What to use |
| --- | --- | --- |
| Does frontier evidence seeking add value after soft suggestions are treated as nonmandatory? | [Incremental_AE_numerical_control_20261120.zip](https://github.com/Martinlee1998/self-confirming-priors/releases/download/v1.2.0/Incremental_AE_numerical_control_20261120.zip) | Table B.9A: six proposals from six calls (A), then nine eligible proposals from twelve further calls (E). |
| Which controllers recover a missing prerequisite, and what happens after the graph is frozen? | [Incremental_B_numerical_control_20261120.zip](https://github.com/Martinlee1998/self-confirming-priors/releases/download/v1.2.0/Incremental_B_numerical_control_20261120.zip) | Table B.9B: matched controller, acquisition-budget and continuation comparisons; includes 14 neural checkpoints. |
| Is it better to request a goal now or request its physical prerequisite first? | [Incremental_BC_native_20261120.zip](https://github.com/Martinlee1998/self-confirming-priors/releases/download/v1.2.0/Incremental_BC_native_20261120.zip) | C: paired native-start trajectories and direct-request development records. The B graph-acquisition estimates in this ZIP are historical. |
| Does waiting for a timeout before challenging a blocked goal lead to repair? | [Incremental_D_timeout_20261120_portable.zip](https://github.com/Martinlee1998/self-confirming-priors/releases/download/v1.2.0/Incremental_D_timeout_20261120_portable.zip) | D: two timeout lengths, two reversals, matched ordinary acquisition and six frozen five-target policy exports. |

The remaining archives supply MC20, branching and native-graph studies, training controls, and historical comparisons:

| Evidence ZIP | Contents and status |
| --- | --- |
| [Round3_evidence_20261120.zip](https://github.com/Martinlee1998/self-confirming-priors/releases/download/v1.2.0/Round3_evidence_20261120.zip) | MC20 matched comparisons for final Figure 9, six individual proposals, overlapping blockers, and the single-edge stone-placement intervention. |
| [Round2_evidence_20261119_release.zip](https://github.com/Martinlee1998/self-confirming-priors/releases/download/v1.2.0/Round2_evidence_20261119_release.zip) | Two original 22-target policy fits, teacher records, direct requests, and tests of the historical mean graph. |
| [Extension_evidence_20261119_round2_complete.zip](https://github.com/Martinlee1998/self-confirming-priors/releases/download/v1.2.0/Extension_evidence_20261119_round2_complete.zip) | Curriculum and controller comparisons, ordinary-first challenges, individual proposals, and stable-enumeration scripted rechecks. |
| [Original_revision_evidence_Nov17.zip](https://github.com/Martinlee1998/self-confirming-priors/releases/download/v1.2.0/Original_revision_evidence_Nov17.zip) | DT17/SU17 comparisons, ES17 acquisition streams, controller-training contrasts, and historical language priors. |
| [Incremental_AE_native_20261120.zip](https://github.com/Martinlee1998/self-confirming-priors/releases/download/v1.2.0/Incremental_AE_native_20261120.zip) | Earlier A/E trajectories, protocol, and returned proposal slots. Its behavioral estimates are superseded by the numerical-control archive. |

`python revision/download_assets.py --list` lists the inventory without downloading. Use `--all` to download all nine archives, or repeat `--asset <id>` to select particular entries. Downloading all nine does not expand the reducer's `--suite all` beyond A/E, B, C and D.

For Table B.9 use the **numerical-control** archives. The earlier implementation could sample a different neural action when the number of rows evaluated together changed. A, E and B were repeated with inference fixed at 32 rows, using the same policies, proposals, streams and maps. The resulting estimates replace the corresponding earlier estimates; they are not independent replications. The direct-request development records, C request-order comparison and D timeout results are unchanged.

For example, after 64 acquisition worlds, frontier evidence seeking minus a fixed soft-initialized graph averaged **+0.0257** distinct achievements per test world in A and **−0.1024** in E. In B, four policies trained on the full demonstration corpus for 20,000 updates each contributed four streams. After 64 worlds per stream, ordinary acquisition recovered the missing stone-to-placement edge in 16/16 graphs; frontier evidence seeking recovered it in 7/16. Recovering that edge did not guarantee more placements.

## Source code, weights and model proposals

The files in `code/<asset-id>/` are byte-for-byte copies of archived Python sources with short, numbered filenames. `CODE_INDEX.json` maps each copy to its original path inside the ZIP. These snapshots are for inspection: run the programs from the separately extracted archives, where their data and imports retain their original paths. To execute a policy rather than reanalyse its records, follow the README in the relevant ZIP for weights, simulator versions and hardware requirements. The six five-target exports in D contain behavior weights, not optimizer state or full training checkpoints.

The [original prompts and three retained proposals](../data/llm/) document the historical DeepSeek prior. Later proposal cohorts, including the unqualified replies where applicable, are recorded with their experiments. Use the saved replies to reconstruct a reported graph; no new model call is required.

The [complete call registry](final/llm/call_registry.json) now links all 49 historical and later API calls, including rejected replies. The separate local Qwen instrument is not counted as an API cohort. Final-paper terminology uses ordinary acquisition (N) and random-number streams; original filenames and scientific record fields are unchanged.

DT17 and SU17 reused historical map banks but executed new trajectories. DT17 re-executed Study 4 with scalar CPU inference; its within-experiment N/DTC equality is not equality to historical trajectories (N repaired 4/8 P1 graphs, versus 5/8 historically). SU17 re-executed Study 2 with variable live CUDA batches of at most 12; its N means were 0.3545/0.20125 for P1/P2, versus historical 0.300/0.201. These are reporting clarifications, not new estimates, and do not isolate a single hardware, batching or update-timing cause.
