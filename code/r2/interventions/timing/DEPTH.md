# When to start challenging the final reversal

The three-request delay allowed some imitation policies to recover DE on
streams 851 and 852. Does G, which starts challenging after just one
ordinary request, recover those graphs too? This follow-up compares the
onsets directly on the same maps. It is not a second independent replication
of the original three-request result.

Use every PPO, BC and newBC fit in CONFIRM.md (four per group), both
streams, the same 40 acquisition and 100 evaluation starts per stream,
the same network weights, tapes, inference width and graph updates.
Cross initial delay 0, 1, 2 or 3 (ES, G, Delay2, Delay3) with challenge cap
3 or 1 per world. Rerun both Delay3 controls and check the trajectories,
graph counts and held-out progress against the earlier records. Keep each
arm's acquired history separate. No extension of the horizon or re-fitting.

The focal comparison is Delay3 minus G at the standard cap of three,
separately in each group. Report full DE repair (9 strictly ordered
observations), partial repair (8), ordered observations per 40 worlds
and frozen progress. Report the same outcomes at the other onsets and cap.
Use equal-weight stream means per fit and descriptive 95% percentile
intervals from all 256 whole-fit resamples per group with linear interpolation.
Count offers on the reversed pair and strict orders on those worlds to
distinguish lack of a challenge from failure to obtain both hits.
Include all outcomes irrespective of direction.
