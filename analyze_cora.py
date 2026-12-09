"""Summarize the submitted CORA frame manifest and delivered outcomes."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
MODELS = ("monodepth2", "midas", "dav2")
BASELINES = ("adapted_yamanaka_patch", "adapted_cheng_object", "full")
ABLATIONS = ("full", "wo_ref", "wo_shape", "wo_bg")
ERRORS = ("reference_error", "structure_error", "background_disturbance")
FLAGS = ("margin_success", "joint_success")


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def joint_pass(row, cutoff):
    return (float(row["signed_margin"]) > 0.2
            and float(row["reference_error"]) <= 0.1
            and float(row["structure_error"]) <= cutoff
            and float(row["background_disturbance"]) <= 0.1)


def load_data():
    manifest = read_csv("CORA_Data_S1.csv")
    frames = {r["sample_id"]: r for r in manifest}
    if len(frames) != len(manifest) or "" in frames:
        raise ValueError("S1 requires a unique nonempty sample_id per frame")
    diagnostic = {sid for sid, r in frames.items() if r["diagnostic_subset"] == "1"}
    runs = defaultdict(dict)
    for r in read_csv("CORA_Data_S2.csv"):
        key = r["model"], r["variant"], r["seed"]
        sid = r["sample_id"]
        if sid not in frames or sid in runs[key]:
            raise ValueError(f"Unmatched or duplicate sample_id {sid} in {key}")
        if r["eligible"] == "1":
            computed = (float(r["signed_margin"]) > 0.2, joint_pass(r, 1.0))
            if tuple(r[f] for f in FLAGS) != tuple(str(int(v)) for v in computed):
                raise ValueError(f"Success flags disagree with measured outcomes for {key}, {sid}")
        elif r["eligible"] != "0" or any(r[f] for f in (*FLAGS, *ERRORS, "signed_margin")):
            raise ValueError(f"Invalid exclusion for {key}, {sid}")
        runs[key][sid] = r

    for (_, variant, _), records in runs.items():
        expected = frames.keys() if variant in BASELINES else diagnostic
        if records.keys() != expected:
            raise ValueError(f"Incomplete or unexpected sample IDs for {variant}")
    eligible_ids = [{r["sample_id"] for r in eligible(runs, model)} for model in MODELS]
    common = set.intersection(*eligible_ids)
    if common != {sid for sid, r in frames.items() if r["common_eligible"] == "1"}:
        raise ValueError("S1 common_eligible disagrees with the S2 eligibility intersection")
    return frames, runs, diagnostic, common


def eligible(runs, model, variant="full", seed="123", ids=None):
    records = runs[model, variant, seed]
    return [r for sid, r in records.items()
            if r["eligible"] == "1" and (ids is None or sid in ids)]


def successes(rows, flag):
    return sum(int(r[flag]) for r in rows)


def rate(rows, flag):
    return 100 * successes(rows, flag) / len(rows)


def fraction(rows, flag="joint_success"):
    if not rows:
        return "--"
    return f"{successes(rows, flag)}/{len(rows)} ({rate(rows, flag):.2f}%)"


def stage_rates(runs, model, ids):
    random = [eligible(runs, model, "random_patch", str(seed), ids) for seed in range(3)]
    pair = eligible(runs, model, "pair_only", ids=ids)
    full = eligible(runs, model, ids=ids)
    return [(mean(rate(rows, f) for rows in random), rate(pair, f), rate(full, f))
            for f in FLAGS]


def medians(rows):
    return tuple(median(float(r[field]) for r in rows) for field in ERRORS)


def main():
    frames, runs, diagnostic, common = load_data()
    sizes = Counter(len(records) for records in runs.values())
    print(f"S1: {len(frames)} distinct frames; diagnostic: {len(diagnostic)}; common: {len(common)}")
    print(f"S2: {len(runs)} runs; {sum(size * n for size, n in sizes.items())} records")
    for size, n in sorted(sizes.items()):
        print(f"  {n} runs x {size} frames")
    print("\nTable 1 | model | margin | joint | joint on common frames")
    for model in MODELS:
        rows = eligible(runs, model)
        print(model, fraction(rows, FLAGS[0]), fraction(rows), fraction(eligible(runs, model, ids=common)))
    print("\nTable 2 | model | method | margin | joint | RefErr | SPE | BD")
    for model in MODELS:
        for variant in BASELINES:
            rows = eligible(runs, model, variant)
            print(model, variant, fraction(rows, FLAGS[0]), fraction(rows),
                  *(f"{v:.4f}" for v in medians(rows)))
    print("\nTable 3 | model | random | pair-only | full (margin%/joint%)")
    for model in MODELS:
        stages = zip(*stage_rates(runs, model, diagnostic))
        print(model, *(f"{m:.2f}/{j:.2f}" for m, j in stages))
    print("\nTable 4 | model | variant | margin%/joint% | RefErr | SPE | BD")
    for model in MODELS:
        for variant in ABLATIONS:
            rows = eligible(runs, model, variant, ids=diagnostic)
            print(model, variant, f"{rate(rows, FLAGS[0]):.2f}/{rate(rows, FLAGS[1]):.2f}",
                  *(f"{v:.4f}" for v in medians(rows)))
    print("\nTable 5 | model | joint at SPE cutoffs 0.8, 1.0, 1.2")
    for model in MODELS:
        rows = eligible(runs, model)
        for cutoff in (0.8, 1.0, 1.2):
            n = sum(joint_pass(r, cutoff) for r in rows)
            print(model, cutoff, f"{n}/{len(rows)} ({100*n/len(rows):.1f}%)")
    print("\nTable S1 | sequence | frames | model | within sequence | sequence omitted")
    for seq in sorted({r["source_sequence"] for r in frames.values()}):
        group = {sid for sid, r in frames.items() if r["source_sequence"] == seq}
        for model in MODELS:
            print(seq, len(group), model, fraction(eligible(runs, model, ids=group)),
                  fraction(eligible(runs, model, ids=frames.keys() - group)))


if __name__ == "__main__":
    main()
