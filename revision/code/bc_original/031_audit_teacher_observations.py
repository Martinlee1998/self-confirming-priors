"""Check fixed teacher coverage and observable/label timing from saved arrays."""
import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import numpy as np

FOCUS = ("collect_wood", "place_table", "make_wood_pickaxe", "collect_stone",
         "place_stone", "make_wood_sword", "make_iron_sword", "eat_cow")
FIELDS = {"pixels", "hud16", "achieved22", "prev_action", "prev_observable_achievement_delta",
          "ego_delta", "facing", "episode_boundary", "target_onehot22", "normalized_target_age", "labels"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tarfile.open(args.archive) as archive:
        listed = [item for item in archive if item.isfile()]
        members = {item.name: item for item in listed}
        assert len(members) == len(listed), "Duplicate archive members"
        plan = json.load(archive.extractfile(members["corpus/plan.json"]))
        summary = json.load(archive.extractfile(members["corpus/complete.json"]))
        targets = [item[1] for item in plan["scheduled"][:22]]
        assert len(set(targets)) == 22 and plan["horizon"] == 1024
        cycle = targets + list(FOCUS) * 3
        expected_plan = [[42100000 + k, cycle[k % 46]] for k in range(5888)]
        assert plan["scheduled"] == expected_plan
        expected_names = {"corpus/plan.json", "corpus/complete.json"}
        counts, first_hits, total = defaultdict(Counter), Counter(), Counter()
        for seed, target in expected_plan:
            prefix = f"corpus/{seed}"
            expected_names.add(prefix + ".json")
            row = json.load(archive.extractfile(members[prefix + ".json"]))
            assert row["seed"] == seed and row["target"] == target
            n = row["steps"]
            assert type(n) is int and 0 <= n <= 1024
            hits = row["first_hits"]
            assert set(hits) <= set(targets)
            assert all(type(value) is int and 0 < value <= n for value in hits.values())
            assert row["target_hit"] == (target in hits)
            assert row["focal_hit_at_192"] == (hits.get(target, 1025) <= 192)
            c = counts[target]
            c.update(maps=1, steps=n, hit192=int(row["focal_hit_at_192"]),
                     hit=int(row["target_hit"]), zero=int(n == 0))
            total.update(episodes=1, actions=n, nonempty=int(n > 0))
            first_hits.update(hits.keys())
            if n == 0:
                assert prefix + ".npz" not in members
                continue
            expected_names.add(prefix + ".npz")
            data = archive.extractfile(members[prefix + ".npz"]).read()
            # Inspect image headers without decompressing image tensors.
            with ZipFile(io.BytesIO(data)) as compressed:
                with compressed.open("pixels.npy") as handle:
                    version = np.lib.format.read_magic(handle)
                    assert version in ((1, 0), (2, 0))
                    header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                              else np.lib.format.read_array_header_2_0)(handle)
                assert header == ((n, 64, 64, 3), False, np.dtype("uint8"))
            with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
                assert set(arrays.files) == FIELDS
                labels, previous = arrays["labels"], arrays["prev_action"]
                assert labels.shape == previous.shape == (n,)
                assert labels.dtype == previous.dtype == np.int64
                assert np.all((labels >= 0) & (labels < 17))
                assert previous[0] == -1 and np.array_equal(previous[1:], labels[:-1])
                boundary = arrays["episode_boundary"]
                assert boundary.shape == (n,) and boundary.dtype == bool
                assert boundary[0] and not boundary[1:].any()
                onehot = np.zeros((n, 22), dtype=np.float32)
                onehot[:, targets.index(target)] = 1
                assert np.array_equal(arrays["target_onehot22"], onehot)
                achieved = np.zeros((n, 22), dtype=np.float32)
                for name, step in hits.items():
                    achieved[step:, targets.index(name)] = 1
                assert np.array_equal(arrays["achieved22"], achieved), (seed, "pre-action achievement timing")
                delta = achieved - np.concatenate([np.zeros((1, 22), np.float32), achieved[:-1]], axis=0)
                assert np.array_equal(arrays["prev_observable_achievement_delta"], delta), (seed, "observable delta")
                age = (np.minimum(np.arange(n), 1000) / 1000).astype(np.float32)
                assert np.array_equal(arrays["normalized_target_age"], age), (seed, "age")
                for name, width in (("hud16", 16), ("ego_delta", 2), ("facing", 2)):
                    values = arrays[name]
                    assert values.shape == (n, width) and np.isfinite(values).all()
        assert set(members) == expected_names
        assert total["episodes"] == summary["episodes"] == 5888
        assert total["actions"] == summary["positions"] == 208582
        assert {name: dict(value) for name, value in counts.items()} == summary["per_target"]
        output = dict(passed=True, **dict(total), empty=total["episodes"] - total["nonempty"],
                      all_scheduled_maps_retained=True, public_observation_fields=sorted(FIELDS - {"labels"}),
                      previous_action_labels_match=True, pre_action_achievement_and_delta_timing_match=True,
                      per_target={name: dict(value) for name, value in counts.items()},
                      incidental_or_requested_first_hits=dict(first_hits))
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in output.items()
                      if key not in ("per_target", "incidental_or_requested_first_hits")}))


if __name__ == "__main__":
    main()
