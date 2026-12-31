# Fixed five-target replication (before any additional five-target training)
Use seeds 29001103..29001106 as four independent BC initializations, without
selecting policies by progress. Keep the same 512-world, 21,143-label ABCDE
demonstrations and 4,000 updates. Use the original training runtime (torch
2.5.1+cu121) and a 32-lane policy and softmax on RTX 4080 Laptop with torch
2.13.0+cu130 for evaluation, as in the matched five-target panel. Use the
complete panel including P1, P2, CD, DE and both streams 301/302; 40 acquisition
and 100 frozen maps per stream. Keep all four fits, separate from the earlier
two BC policies and the PPO panel. No hyperparameter or delay tuning.
Primary: full reversal repair count and paired progress G minus immediate ES
for each of P2, CD and DE. Show O and F and how often the correct order
reaches C, D, E. Use P1 and delays 2,3 to diagnose timing, not to pick winners.
Pair by map within each stream, average streams by fit; report fit means
and descriptive intervals from all 4^4 ordered fit resamples. Report both
directions of partial repair. Never treat maps as independent policies.
