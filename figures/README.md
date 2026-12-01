# Figures

## Final matched comparison

[`matched_comparison.pdf`](matched_comparison.pdf) is final Figure 9: MC20 matched comparators, streams 301/302. It uses [matched_figure_summary.json](../revision/results/round3/matched_figure_summary.json); [matched_independent_root.json](../revision/results/round3/matched_independent_root.json) provides the independent audit. Regenerate it from the repository root:

```sh
python -m pip install -r code/requirements-figures.txt
python code/run.py matched-figure
```

The output is `code/generated_figures/fig9_matched_comparison.pdf`; the included PDF is not overwritten. This plots the saved summary. To rebuild the matched summary from archived records, use the `round3` command in the [paper map](../revision/PAPER_MAP.md).

## Historical illustrations

These three retained illustrations predate the final manuscript and are not presented as its current figure files:

- [`prior_provenance.pdf`](prior_provenance.pdf): offline LLM prior and its relationship to the five-achievement studies.
- [`method_overview.pdf`](method_overview.pdf): graph updates, target selection, acquisition, and frozen evaluation.
- [`baseline_comparison.pdf`](baseline_comparison.pdf): comparator results from the original, separate evaluation banks. This is **not final Figure 9**, which uses MC20 matched starts.

The [code guide](../code/README.md#figures) maps historical generator filenames to final figure numbers. The PDFs here are selected figures, not the full manuscript.
