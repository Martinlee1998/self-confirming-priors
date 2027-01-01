# New starts and independent imitation fits

The timing panel on streams 301/302 showed a cap effect on Swap-CD
for imitation after two initial ordinary requests. Test this finding
on fresh fits and fresh maps. The comparison concerns a fixed delay,
not a scheduler that knows which edge to repair during execution.

Use the same ABCDE teacher corpus (512 starts, 21,143 actions, 4,000
Adam updates). Train with seeds 29001107 through 29001110 and keep
all four fits. Use two new streams 851 and 852 in the standard P2 bank
generator (acquisition candidates 33650001..33650056 and
33651001..33651056; test candidates start 200 later and span 116).
Take the first 40 and 100 qualified maps, respectively, before acting.
Retain any prefix exclusions. The same maps serve all conditions.
Replicate on the previous four imitation fits and the original four
PPO fits, separately, to distinguish changes in maps from changes in fits.

* Primary outcome: full repair on CD, one challenge per world minus
  three with two ordinary requests before ES. Report mean paired
  differences in full repair and the companion frozen progress, total
  C-before-D observations and partial repairs. A tie after eight
  observations is not full repair.
* Other fixed comparisons of one versus three: G on P2 and CD, and
  three initial ordinary requests on DE. Include every cell. Retain the
  original admission, windows, cooldown, memory, evidence updates, fixed
  softmax width 32 and common draws. Each condition carries its own
  graph across acquisition and uses ordinary frozen evaluation.
* For each controller average its two paired streams equally. For each
  four-fit group report the four contrasts, mean and descriptive 95%
  percentile interval over all 256 ordered whole-fit resamples with
  linear interpolation. Keep groups and the original panel separate.
  No additional seed, map or delay choices based on results.
