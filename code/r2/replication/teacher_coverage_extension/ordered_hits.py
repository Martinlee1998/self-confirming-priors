"""Follow each reversed pair from focal command to ordered hits in acquisition."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

PAIRS = dict(P1="AB", P2="BC", CD="CD", DE="DE")
RULES = ("N", "ES", "G", "Delay2", "Delay3")


def graph(folder, maps, prior, fit, stream):
    pair = PAIRS[prior]
    a, b = pair
    start = "ABCDE".index(a)
    mask = "1" * start + "0" * (5 - start)
    totals = {rule: Counter() for rule in RULES}
    assert len(maps) == len({m["world"] for m in maps}) == 40
    for i, m in enumerate(maps, 1):
        world = m["world"]
        row = json.loads((folder / f"acq_{world}.json").read_bytes())
        assert row["identity"] == [prior, fit, stream, world]
        assert row["ordinal"] == i and row["phase"] == "acq"
        for rule, counts in totals.items():
            trial = row["arms"][rule]
            ta, tb = (trial["first_hit_steps"][goal] for goal in pair)
            assert tb is None or (ta is not None and ta < tb)
            focal = [c for c in trial["challenges"] if c["pair"] == [a, b]]
            assert len(focal) <= 1
            window = False
            if focal:
                q = focal[0]["selection_index"]
                commands = trial["decisions"]
                assert commands[q][1:] == [mask, a, a + "|" + b]
                end = commands[q + 1][0] if q + 1 < len(commands) else trial["step_count"]
                window = ta is not None and commands[q][0] < ta <= end
                assert focal[0]["ordered_pair_yield"] == (tb is not None)
            counts.update(worlds=1, focal_requests=len(focal), first_in_window=int(window),
                          first_in_episode=int(bool(focal) and ta is not None),
                          both_in_episode=int(bool(focal) and tb is not None),
                          both_without_focal=int(not focal and tb is not None),
                          total_ordered=int(tb is not None))
    frozen = json.loads((folder / "freeze.json").read_bytes())
    for rule, counts in totals.items():
        k = 5 * start + start + 1
        g = frozen["graphs"][rule]
        n = counts["total_ordered"]
        assert g["alpha"][k] == 1 + n and g["beta"][k] == 9
        assert (frozen["signatures"][rule] == frozen["signatures"]["O"]) == (n > 8)
        yield dict(prior=prior, pair=pair, fit=fit, stream=stream, rule=rule, **counts,
                   tied=int(n == 8), full_repair=int(n > 8))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True, help="Directory containing formal/full")
    cli.add_argument("--out", type=Path, required=True, help="Output directory")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Run without -O")
    rows = []
    for fit in range(29001103, 29001107):
        folder = args.root / "formal/full" / str(fit)
        bank = json.loads((folder / "bank.json").read_bytes())
        for prior in PAIRS:
            for stream in (301, 302):
                name = f"{prior}_{stream}"
                rows.extend(graph(folder / name, bank[name]["acq"], prior, fit, stream))
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "ordered_hits_BC4.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
