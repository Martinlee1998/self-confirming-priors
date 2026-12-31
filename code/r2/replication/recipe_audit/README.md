# What did the native challenges test?

A challenge requests target *j* while blocker *i* is unfinished. Its credit
requires the first hit of *j* strictly before the first hit of *i* in that
episode. If the game itself requires *i* for *j*, this order is impossible.
The controller may still complete *j* by achieving *i* along the way.

## Reproduce the counts

Run here with Python 3.10+ (standard library). Use the corrected numerical
controls for ES and the native follow-up records for G. Either ZIP may be
replaced by its extracted root.

```sh
python -B audit.py --ae Incremental_AE_numerical_control_20261120.zip --native Native22_records.zip --out historical
python -B audit.py --cross path/to/cross22_records --out replication
```

The second command reads the eight additional fitted policies (41101003 to
41101010) from a directory or ZIP with one set of `acq_001.jsonl.gz` through
`acq_064.jsonl.gz` per fit. It separates the two acquisition banks and does
not count a frozen test as another challenge. Pass all three inputs to write
one set of tables. Missing fits or incomplete acquisition grids stop the run.

- `summary.csv`: episodes and challenges by cohort, acquisition bank and rule.
  A pools two original streams (seeds starting at 42010000 and 42012000);
  E uses one (42410000). Both use fits 41101001 and 41101002. Bank 0 of the
  replication reuses the E acquisition maps; bank 1 starts at 42510000.
  Each acquisition run has 64 worlds. A has six proposals; E and the
  replication use the same nine validation proposals.
  `only_direct_candidates` counts decisions for which *every* available
  challenge would have tested a direct prerequisite. `direct_blocker_first`
  counts chosen direct tests in which both hits occurred (blocker first).
  These are decisions, not distinct episodes or independent trials.
- `by_fit.csv`: the same counts by fitted controller.
- `by_pair.csv`: counts by blocker and probe. The six outcomes are mutually
  exclusive. `probe_first` and `blocker_first` require both hits. Ties, single
  hits and two missing hits earn no credit. Counts cover the whole episode,
  not just the command window. Repeated maps and challenges are not
  independent replicates.

## Why these requirements are strict

`direct_requirements.csv` records necessary first hits, not a complete
ordering or a policy. Every semicolon means **and**. We count only a
direct action check; no transitive closure. `other` means the blocker is
not on this list for that target, not that the proposed order is feasible.
For example, making a wooden pickaxe precedes mining the stone needed to
place it, but placement checks inventory stone, not possession of a pickaxe.

The following paths refer to Crafter 1.8.3. This mapping applies to native
resets, not planner handoffs.

- `env.py:70–81`, `objects.py:69–75`, `data.yaml:41–55`: the player starts
  with zero achievement counters, no building or crafting materials, no
  saplings and no tools. Food, water, energy and health are not empty.
  `worldgen.py:10–76` creates no tables, furnaces or plants. Balancing
  adds only zombies, skeletons and cows (`env.py:141–156`). Combat grants
  no tools or building materials (`objects.py:181–212`).
- `data.yaml:57–78` and `objects.py:214–261` give 28 direct requirements.
  Mining checks the named pickaxe, not an interchangeable tier. Placement
  spends one stone, two wood, four stone or one sapling for a stone, table,
  furnace or plant, respectively. Crafting requires every listed ingredient
  and every listed nearby facility. Only collection supplies these materials;
  only crafting supplies the tools; only player placement creates facilities.
  Mining a placed stone still requires the wooden pickaxe. The CSV records
  a necessary prior hit, not the number of units still available.
- One further check is in `objects.py:187–193,231–248,387–409`: eating a plant
  requires a ripe plant. The player must previously have planted it.
  Cow, skeleton and zombie interactions permit unarmed damage. No sword
  is required. Drink collection, wood collection, sapling collection and
  waking do not require another achievement.
- Each step takes just one material, crafting, placement or object action
  (`objects.py:99–124`). Successful actions update their achievement
  counters on that step. Consequently the checks above require a *strictly
  earlier* hit. Waking can accompany another event, so it has no fixed
  action ID. No first-hit tie counts as an ordered observation.

The audit reads probe and blocker from the decision, verifies the initial
mask, logged action at each hit and the required first-hit order, then checks
the observed order against the stored credit. A rule violation stops the
audit rather than discarding an episode. This classification is descriptive;
the scheduler never sees it.
