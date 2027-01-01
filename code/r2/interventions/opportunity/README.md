# Where timeout challenges yield evidence

Run with Python 3.9+ (standard library only) on the [DT20 records](https://github.com/Martinlee1998/self-confirming-priors/releases/download/v1.2.0/Incremental_D_timeout_20261120_portable.zip):

```sh
python opportunities.py Incremental_D_timeout_20261120_portable.zip --out opportunities.json
```

The input can also be the extracted directory containing `timeout_validation`, its six
`raw_*.tar.gz` archives, or the extracted `formal` directory. Without `--out`, the script
prints JSON. It checks first-hit order, window hits, count transitions and repair
thresholds for each graph, then reports each panel's totals and 12 graph records
(six policies, two streams each, 40 acquisition worlds per graph). Only the timeout
rule with one qualifying timeout is analyzed; no evaluation worlds are used.

P1 uses *b* = table and *t* = wooden pickaxe; P2 uses *b* = wooden pickaxe and
*t* = stone. At world start the previous number of ordered pairs determines the
stage: blocked (0–7), neutral (8) or repaired (9+). Counts below are **worlds**,
except for `repeat_windows` and `repeat_b`, which count extra challenge windows
at the disputed mask and how many of those hit *b*.

- `entries`: first ordinary query at the disputed mask (00000 or 10000).
- `opportunities`: in a blocked world, *b* occurs in that first *t* window or the
  next window actually opens with a challenge for *b*. In a neutral world, the
  first draw at that mask selects *b*.
- `b_hits`: the early hit or a hit in that first *b* window.
  `ordered_on_route` additionally requires *t* strictly later in the same world.
  `ordered` includes every strict pair, even those obtained by another route.
- `three_windows_or_pair`: at least three window lengths of play from entry
  or both hits by termination. This diagnostic is not an entry requirement.

For P2 at 100 actions, 410 first challenges yielded 45 pickaxes and 20 subsequent
stone hits. Eight additional challenges yielded no pickaxes. These are pooled
counts, not lower bounds on success conditional on past worlds.
