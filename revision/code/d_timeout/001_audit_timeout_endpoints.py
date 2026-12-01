"""Reconstruct D endpoints from compressed raw records, without experiment imports."""
import argparse
from collections import Counter, defaultdict
import copy
import itertools
import json
import math
from pathlib import Path
import tarfile

TARGETS = "ABCDE"
ARMS = ("N100", "DTC100", "N1000", "DTC1000")
ACTORS = (2026081911, 2026081912, 2026081913, 2026081914, 29001101, 29001102)


def score(graph, source, target):
    k = TARGETS.index(source) * 5 + TARGETS.index(target)
    return graph["alpha"][k] / (graph["alpha"][k] + graph["beta"][k])


def provider_signature(graph):
    signature = []
    for bits in itertools.product((False, True), repeat=5):
        missing = [t for t, hit in zip(TARGETS, bits) if not hit]
        if not missing:
            continue
        eligible = [t for t in missing if all(s == t or score(graph, s, t) <= .5 for s in missing)]
        if not eligible:
            costs = {t: math.fsum(score(graph, s, t) for s in missing if s != t) for t in missing}
            eligible = [t for t in missing if math.isclose(costs[t], min(costs.values()), rel_tol=0, abs_tol=1e-12)]
        signature.append(eligible)
    return signature


def load_archive(path, actor):
    prefix = f"formal/{actor}/"
    rows, artifacts = {}, {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            assert member.name.startswith(prefix) and ".." not in Path(member.name).parts
            key = member.name[len(prefix):]
            assert key not in rows and key not in artifacts
            value = json.load(archive.extractfile(member))
            (rows if "/" in key else artifacts)[key] = value
    assert len(rows) == 560 and artifacts["complete.json"]["physical"] == 2240
    return rows, artifacts


def check_lane(before, after, lane, phase):
    hits = lane["first_hit_steps"]
    assert set(hits) == set(TARGETS)
    n = lane["step_count"]
    assert 0 < n <= 10000 and n == len(lane["actions"])
    assert all(type(a) is int and 0 <= a < 17 for a in lane["actions"])
    present = [t for t in TARGETS if hits[t] is not None]
    assert all(type(hits[t]) is int and 1 <= hits[t] <= n for t in present)
    assert lane["first_hit_order"] == sorted(present, key=lambda t: (hits[t], t))
    assert lane["final_achievements"] == {t: t in present for t in TARGETS}
    depth = next((i for i, t in enumerate(TARGETS) if t not in present), 5)
    assert lane["canonical_prefix_depth"] == depth and lane["R"] == depth / 5
    assert lane["optimizer_steps"] == 0
    reconstructed = copy.deepcopy(before)
    if phase == "acq":
        for a, b in itertools.permutations(present, 2):
            if hits[a] < hits[b]:
                reconstructed["alpha"][TARGETS.index(a) * 5 + TARGETS.index(b)] += 1
                reconstructed["beta"][TARGETS.index(b) * 5 + TARGETS.index(a)] += 1
        reconstructed["first_hit_count"] += len(present)
        reconstructed["update_count"] += len(lane["updates"])
    else:
        assert not lane["updates"]
    assert reconstructed == after
    assert not any(after["pending_counter"]) and not any(after["pending_positive"])
    end, action_counts, challenges, challenge_actions = 0, Counter(), 0, 0
    for window in lane["windows"]:
        assert window["start_step"] == end
        end = window["end_step"]
        assert window["actions"] == end - window["start_step"] > 0
        assert window["start_mask"] == [hits[t] is not None and hits[t] <= window["start_step"] for t in TARGETS]
        assert window["end_mask"] == [hits[t] is not None and hits[t] <= end for t in TARGETS]
        action_counts[window["target"]] += window["actions"]
        challenges += bool(window["challenge"])
        challenge_actions += window["actions"] if window["challenge"] else 0
    assert end == n and all(action_counts[t] == lane["target_action_counts"][t] for t in TARGETS)
    assert challenges == lane["challenges"] and challenge_actions == lane["challenge_actions"]
    return dict(actions=n, challenge_windows=challenges, challenge_actions=challenge_actions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--actors", type=int, nargs="+", default=ACTORS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert len(set(args.actors)) == len(args.actors) and set(args.actors) <= set(ACTORS)
    bank = {(p["stream"], p["phase"]): p["eligible"] for p in json.loads((args.root / "admitted_bank.json").read_text("utf8"))}
    all_results, physical, actions = [], Counter(), Counter()
    common_fingerprints = {}
    for actor in args.actors:
        rows, artifacts = load_archive(args.root / f"raw_{actor}.tar.gz", actor)
        ledger = json.loads((args.root / f"ledger_{actor}.json").read_text("utf8"))
        old_cells = {(c["prior"], c["stream"]): c for c in ledger["cells"]}
        actor_counts, actor_actions = Counter(), Counter()
        for prior, stream in itertools.product(("P1", "P2"), (401, 402)):
            source, target = ("A", "B") if prior == "P1" else ("B", "C")
            initial = previous = None
            costs = {arm: Counter() for arm in ARMS}
            ys = defaultdict(list)
            for phase in ("acq", "eval"):
                assert len(bank[stream, phase]) == (40 if phase == "acq" else 100)
                for entry in bank[stream, phase]:
                    row = rows[f"{prior}_{stream}/{phase}_{entry['world']}.json"]
                    assert row["identity"] == [prior, actor, stream, entry["world"]]
                    assert row["phase"] == phase and row["start_digest"] == entry["digest"]
                    key = (stream, phase, entry["world"])
                    fingerprint = [row["start_digest"], row["uniform_digests"]]
                    assert common_fingerprints.setdefault(key, fingerprint) == fingerprint
                    if initial is None:
                        initial = row["before"]["N100"]
                        assert all(g == initial for g in row["before"].values())
                        assert score(initial, target, source) == .9 and score(initial, source, target) == .1
                    if previous is not None:
                        assert previous == row["before"]
                    if phase == "eval":
                        assert row["before"] == row["after"] == artifacts["frozen.json"][f"{prior}_{stream}"]
                    for arm in ARMS:
                        counts = check_lane(row["before"][arm], row["after"][arm], row["arms"][arm], phase)
                        actor_counts[phase] += 1
                        actor_actions[phase] += counts["actions"]
                        if phase == "acq":
                            costs[arm].update(counts)
                        else:
                            ys[arm].append(row["arms"][arm]["R"])
                    previous = row["after"]
            oracle = copy.deepcopy(initial)
            for a, b in ((source, target), (target, source)):
                k = TARGETS.index(a) * 5 + TARGETS.index(b)
                oracle["alpha"][k], oracle["beta"][k] = oracle["beta"][k], oracle["alpha"][k]
            result = {"actor": actor, "prior": prior, "stream": stream, "arms": {}, "contrasts": {}}
            reported = old_cells[prior, stream]
            for arm in ARMS:
                graph = previous[arm]
                wrong, correct = score(graph, target, source), score(graph, source, target)
                repaired = "none" if wrong > .5 else ("full" if correct > .5 else "partial")
                summary = dict(repaired=repaired, wrong_score=wrong, correct_score=correct,
                               whole_provider_equal_oracle=provider_signature(graph) == provider_signature(oracle),
                               frozen_R=math.fsum(ys[arm]) / 100, evaluation_worlds=100)
                for key, value in summary.items():
                    assert reported["arms"][arm][key] == value, (actor, prior, stream, arm, key)
                for key, value in costs[arm].items():
                    assert reported["arms"][arm]["acquisition"].get(key, 0) == value
                summary["acquisition_costs"] = dict(costs[arm])
                result["arms"][arm] = summary
            for horizon in (100, 1000):
                n, d = f"N{horizon}", f"DTC{horizon}"
                differences = [v - u for u, v in zip(ys[n], ys[d])]
                summary = dict(delta_frozen_R=math.fsum(differences) / 100,
                               extra_total_actions=costs[d]["actions"] - costs[n]["actions"],
                               gross_challenge_actions=costs[d]["challenge_actions"],
                               paired_map_wins=sum(x > 0 for x in differences),
                               paired_map_ties=sum(x == 0 for x in differences),
                               paired_map_losses=sum(x < 0 for x in differences))
                assert summary == reported["contrasts"][str(horizon)]
                result["contrasts"][str(horizon)] = summary
            all_results.append(result)
        assert dict(actor_counts) == ledger["physical"] == {"acq": 640, "eval": 1600}
        assert dict(actor_actions) == ledger["actions"]
        physical.update(actor_counts)
        actions.update(actor_actions)
    output = dict(passed=True, actors=args.actors, physical=dict(physical), actions=dict(actions),
                  matched_distinct_worlds=len(common_fingerprints), cells=all_results)
    with args.out.open("x", encoding="utf8") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in output.items() if k != "cells"}))


if __name__ == "__main__":
    main()
