"""Count first opportunities and ordered hits in the released DT20 timeout trials."""

import argparse
import json
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

POLICIES = (2026081911, 2026081912, 2026081913, 2026081914, 29001101, 29001102)
STREAMS = (401, 402)
PAIRS = {"P1": "AB", "P2": "BC"}
LENGTHS = (100, 1000)
STAGES = ("blocked", "neutral", "repaired")


def stage_counts():
    shared = ("worlds", "ordered")
    active = shared + ("entries", "three_windows_or_pair", "opportunities", "b_hits",
                       "ordered_on_route")
    blocked = active + ("early_b", "early_ordered", "both_in_first_t_window",
                        "ended_before_challenge_without_b", "first_challenge",
                        "first_challenge_b", "first_challenge_ordered", "repeat_windows",
                        "repeat_b")
    return {s: Counter(dict.fromkeys(names, 0)) for s, names in
            zip(STAGES, (blocked, active, shared))}


def records(source):
    """Stream acquisition records, without extracting files to disk."""
    def read_archive(file):
        with tarfile.open(fileobj=file, mode="r:gz") as archive:
            for item in archive:
                if item.isfile() and Path(item.name).match("acq_*.json"):
                    yield json.load(archive.extractfile(item))

    if source.is_file():
        with ZipFile(source) as archive:
            for actor in POLICIES:
                yield from read_archive(BytesIO(archive.read(
                    f"timeout_validation/raw_{actor}.tar.gz")))
    else:
        if (source / "timeout_validation").is_dir():
            source = source / "timeout_validation"
        if (source / "formal").is_dir():
            source = source / "formal"
        for actor in POLICIES:
            if (source / str(actor)).is_dir():
                for item in (source / str(actor)).glob("*/acq_*.json"):
                    yield json.loads(item.read_bytes())
            else:
                with (source / f"raw_{actor}.tar.gz").open("rb") as handle:
                    yield from read_archive(handle)


def check_counts(graph, idx, count):
    # After k observed orders, b -> t has (1+k,9) and t -> b has (9,1+k).
    forward = 5 * idx + idx + 1
    reverse = forward + 4
    for edge, alpha, beta in ((forward, 1 + count, 9), (reverse, 9, 1 + count)):
        assert graph["alpha"][edge] == alpha and graph["beta"][edge] == beta


def count_world(row, length, prior, previous):
    arm = f"DTC{length}"
    b, t = PAIRS[prior]
    idx = "ABCDE".index(b)
    lane = row["arms"][arm]
    hits = lane["first_hit_steps"]
    tb, tt = hits[b], hits[t]
    paired = tt is not None
    assert not paired or (tb is not None and 0 < tb < tt <= lane["step_count"])
    check_counts(row["before"][arm], idx, previous)
    check_counts(row["after"][arm], idx, previous + int(paired))
    c = Counter(worlds=1, ordered=int(paired))
    if previous >= 9:
        return "repaired", c

    stage = "blocked" if previous < 8 else "neutral"
    prefix = [True] * idx + [False] * (5 - idx)
    at_mask = [w for w in lane["windows"] if w["start_mask"] == prefix]
    if not at_mask:
        return stage, c  # No claim about trajectories that bypass the query.
    f = at_mask[0]
    assert not f["challenge"] and f["preceding_qualifying_timeout"] is None
    assert tb is None or tb > f["start_step"]
    for w in at_mask:
        step = hits[w["target"]]
        assert w["target_hit"] == (step is not None and w["start_step"] < step <= w["end_step"])
    c["entries"] = 1
    c["three_windows_or_pair"] = int(paired or lane["step_count"] - f["start_step"] >= 3 * length)

    if stage == "neutral":
        # The first ordinary draw can already select b, without a timeout.
        assert set(f["ordinary_support"]) == {b, t} and f["target"] in (b, t)
        opportunity = f["target"] == b
        hit = opportunity and f["target_hit"]
    else:
        assert f["target"] == t and f["ordinary_support"] == [t]
        early = tb is not None and tb <= f["end_step"]
        c["early_b"] = int(early)
        c["early_ordered"] = int(early and paired)
        c["both_in_first_t_window"] = int(f["target_hit"])
        challenges = [w for w in at_mask if w["challenge"]]
        if challenges:
            first = challenges[0]
            assert not early and f["qualifying_ordinary_timeout"]
            assert f["actions"] == length and f["end_step"] == first["start_step"]
            assert all(w["target"] == b and w["frontier"] == [b] for w in challenges)
            c["first_challenge"] = 1
            c["first_challenge_b"] = int(first["target_hit"])
            c["first_challenge_ordered"] = int(first["target_hit"] and paired)
            c["repeat_windows"] = len(challenges) - 1
            c["repeat_b"] = sum(w["target_hit"] for w in challenges[1:])
        elif not early:
            assert f["end_step"] == lane["step_count"]
            c["ended_before_challenge_without_b"] = 1
        opportunity = early or bool(challenges)
        hit = early or bool(c["first_challenge_b"])

    c["opportunities"] = int(opportunity)
    c["b_hits"] = int(hit)
    c["ordered_on_route"] = int(hit and paired)
    return stage, c


def summarize(source):
    rows = defaultdict(dict)
    for row in records(source):
        prior, actor, stream, world = row["identity"]
        assert row["phase"] == "acq" and world not in rows[prior, actor, stream]
        rows[prior, actor, stream][world] = row
    assert set(rows) == set(product(PAIRS, POLICIES, STREAMS))
    panels = []
    for prior, length in product(PAIRS, LENGTHS):
        total = stage_counts()
        graphs = []
        for actor, stream in product(POLICIES, STREAMS):
            bank = rows[prior, actor, stream]
            assert len(bank) == 40
            counts = stage_counts()
            k = 0
            for world in sorted(bank):
                stage, values = count_world(bank[world], length, prior, k)
                counts[stage].update(values)
                total[stage].update(values)
                k += values["ordered"]
            assert counts["blocked"]["ordered"] == min(k, 8)
            assert counts["neutral"]["ordered"] == int(k >= 9)
            graphs.append(dict(policy=actor, stream=stream, ordered=k,
                               unblocked=k >= 8, repaired=k >= 9, stages=counts))
        assert sum(c["worlds"] for c in total.values()) == 480
        panels.append(dict(prior=prior, pair=PAIRS[prior], window_actions=length,
                           unblocked_graphs=sum(g["unblocked"] for g in graphs),
                           repaired_graphs=sum(g["repaired"] for g in graphs),
                           stages=total, graphs=graphs))
    return {"suite": "DT20", "kappa": 1, "panels": panels}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Released D zip or extracted record directory")
    parser.add_argument("--out", type=Path, help="Output JSON (default: stdout)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to verify the acquisition records.")
    result = json.dumps(summarize(args.source), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(result, encoding="utf-8")
    else:
        print(result, end="")
