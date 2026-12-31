# Does waiting one query still help with broader controller training?

Protocol set before evaluating the enriched controllers on the nine validation
proposals. Use the existing four full-corpus paths 42110001 through 42110004,
including both the 4,000 and 20,000 update checkpoints of each path. Both are
on the same initial optimization trajectory with 5,888 scheduled teacher starts,
not a restarted optimizer. Do not treat stages as new fits or use performance
to select checkpoints. The primary eight-fit analysis on the 512-start corpus
is separate and unchanged. Different training corpora also change the sampling
recipe, not just the amount of data.

To isolate the role of training stage in the additional test, replicate both
crossed banks of native_plan.md at both stages, with the same frozen proposals,
starts, draws, budgets and width of 32. Train nothing further on these maps.
For each stage average G minus ES coverage within each path. The primary
stage comparison is the paired change in that contrast (20k minus 4k);
report all four values and percentile intervals using all 256 ordered
resamples of whole paths. Show coverage relative to fixed, G versus N,
breakdowns by bank and proposal and the number of reverse-order challenge
credits at both stages. The additional tests assess sensitivity to a change
in controller training; they do not select a training budget or revise the
earlier primary outcome.
