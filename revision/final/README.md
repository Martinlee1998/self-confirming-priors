# Final-revision records

These records support the final paper's uncertainty analyses, model-call accounting, mechanism census, and supplementary branching/request-order tables. They reuse existing executions; no policy was trained or language model queried for this update.

From the repository root, with Python 3.10 or later:

```sh
python revision/final/reproduce.py
python -m unittest discover -s revision/final -p "test_*.py"
```

The first command verifies the [record manifest](records.json), checks all 98 prompt/response links for 49 recorded API calls, recomputes Tables S1/S2 from the saved aggregate inputs, repeats the complete 160-world mechanism census, and checks exact controller-cluster intervals from saved controller means. Its JSON report is printed to the terminal; input files are not changed. No separate release assets are needed for these checks.

To also repeat the 100,000-draw proposal and paired-map bootstraps, install [the NumPy dependency](requirements-bootstrap.txt) in an environment with Python 3.11 or later, then run:

```sh
python -m pip install -r revision/final/requirements-bootstrap.txt
python revision/final/reproduce.py --bootstrap
```

The resampling seed is 20261121. Proposal resampling is stratified by model. Paired-map resampling is stratified by acquisition stream, keeping fits, proposals and learned graphs fixed. DTC controller resampling preserves four PPO and two imitation fits. These are retrospective, descriptive intervals over the observed units, not a guarantee about new policies. Binomial-reference repair intervals are retained in the records but are not nominally calibrated intervals for dependent shared-controller streams; this command does not recalculate those reference intervals.

## Contents and limits

| Records | Purpose |
| --- | --- |
| `uncertainty/*.json` | Nine retained summaries with controller, proposal or map means, interval endpoints, bank identities, and placement request/hit counts. |
| `llm/call_registry.json`, `llm/prompts/`, `llm/responses/` | All seven API-call stages, including ineligible replies, plus the separate local Qwen scoring instrument. Model identifiers and original scientific prompt/response content are preserved. |
| `inputs/complex_independent.json` | CS20 acquired-graph and frozen-test aggregates used for the 15 rows of Table S1. Each row is four graphs and 96 executions on 24 common maps, not 96 independent maps. |
| `inputs/c_complete_results.json` | C20 actor/pair aggregates used for Table S2; seven primary actors and four corpus controls stay separate. The 192-action readout is a prefix of the same 1,024-action trial. |
| `inputs/v15_raw/` | All 160 original C1/C3 mechanism world records. The 66 qualifying worlds requested C after A, never requested B, and terminated before the C timeout; paired ordinary acquisition hit B in 52. This is an observed scheduling sequence, not an isolated causal effect. |

The uncertainty checks start from saved resampling units. They do not independently reconstruct those units from every raw trajectory. Likewise, S1/S2 are recomputed from archived aggregate inputs, not by replaying Crafter. The larger trajectory archives and their offline reducers are described in the [revision guide](../README.md). Input checksums and their original workspace-relative source locations are recorded in `records.json`; those source locations document provenance, not runtime dependencies.

The final tabulation includes 24 omission repairs in S1. Across all eleven C20 actors, the 1,024-action endpoint contains 8,765 successful executions with no physical-order counterexamples; this endpoint is not pooled with its 192-action prefixes. B20 placement counts distinguish 446 requests/276 hits under the fixed graph from two requests/one hit under ordinary acquisition, with 1,024 repeated-map executions per arm.

The call registry documents 49 actual API calls, not 49 eligible graphs. Qwen's 924 local scored prompts are separate. Missing provider fingerprints and unspecified sampling defaults prevent an exact live-provider replay claim. All reproduction commands use saved records and make zero provider calls.
