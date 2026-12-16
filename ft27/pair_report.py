"""Compare two public-task runs, preserving unscored trials as unknown."""

import argparse
import json
import math
from pathlib import Path
import statistics


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def ratio(numerator, denominator):
    return numerator / denominator if number(numerator) and number(denominator) and denominator > 0 else None


def overlap_stats(rows):
    if not rows or not all(number(r.get("start_monotonic")) for r in rows):
        return None
    events = []
    for r in rows:
        start = r["start_monotonic"]
        events.extend([(start, 1), (start + r["seconds"], -1)])
    active = peak = 0
    busy = overlap = previous = 0.0
    for now, delta in sorted(events):
        if active:
            busy += now - previous
        if active >= 2:
            overlap += now - previous
        active += delta
        peak = max(active, peak)
        previous = now
    return dict(
        peak_requests=peak,
        active_seconds=busy,
        concurrent_seconds=overlap,
        tokens_per_active_second=ratio(sum(r["tokens"] for r in rows), busy),
    )


def request_stats(path):
    rows = (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    )
    successful = [r for r in rows if r.get("status") == 200]
    measured = [
        r for r in successful if number(r.get("tokens")) and number(r.get("seconds")) and r["seconds"] > 0
    ]
    tokens = sum(r["tokens"] for r in measured)
    seconds = sum(r["seconds"] for r in measured)
    return dict(
        requests=len(rows),
        overlap=overlap_stats(measured),
        length_stops=sum(r.get("finish_reason") == "length" for r in measured),
        max_context_tokens=max(
            (r["prompt"] + r["tokens"] for r in measured if number(r.get("prompt"))), default=None
        ),
        successful_requests=len(successful),
        http_errors=len(rows) - len(successful),
        measured_requests=len(measured),
        measurements_missing=len(successful) - len(measured),
        output_tokens=tokens,
        summed_request_seconds=seconds,
        tokens_per_request_second=ratio(tokens, seconds),
        median_request_tokens_per_second=statistics.median(r["tokens"] / r["seconds"] for r in measured)
        if measured
        else None,
        prompt_tokens=sum(r["prompt"] for r in successful if number(r.get("prompt"))),
        prompt_measurements_missing=sum(not number(r.get("prompt")) for r in successful),
    )


def condition(directory):
    summary = json.loads((directory / "summary.json").read_text())
    if len(summary["candidates"]) != 1:
        raise ValueError("Expected one model per condition")
    model, candidate = next(iter(summary["candidates"].items()))
    plan = directory / "plan.json"
    options = json.loads(plan.read_text())["options"] if plan.exists() else {}
    draft = directory / "draft.json"
    return dict(
        profile=options.get("profile"),
        sampling=options.get("sampling"),
        draft_stats=json.loads(draft.read_text()) if draft.exists() else None,
        model=model,
        job_wall_seconds=summary.get("job_wall_seconds"),
        score=candidate,
        requests=request_stats(directory / "requests.jsonl"),
    )


def compare(directory):
    directory = Path(directory)
    off, eagle = (condition(directory / name) for name in ("off", "eagle3"))
    if any(off[key] != eagle[key] for key in ("profile", "sampling", "model")):
        raise ValueError("Model or sampling profiles differ")
    tasks = {}
    for label, result in (("off", off), ("eagle3", eagle)):
        for row in result["score"]["trials"]:
            tasks.setdefault(row["task"], {"off": [], "eagle3": []})[label].append(row)
    pairs = []
    for name, entries in sorted(tasks.items()):
        valid = all(
            len(entries[label]) == 1
            and entries[label][0].get("reward") in (0, 1)
            and entries[label][0].get("reward") is not None
            for label in ("off", "eagle3")
        )
        a, b = (entries[label][0] if len(entries[label]) == 1 else {} for label in ("off", "eagle3"))
        pairs.append(
            dict(
                task=name,
                comparable=valid,
                off=entries["off"],
                eagle3=entries["eagle3"],
                same_reward=a.get("reward") == b.get("reward") if valid else None,
                trial_speedup=ratio(a.get("seconds"), b.get("seconds")) if valid else None,
            )
        )
    paired = [p for p in pairs if p["comparable"]]
    return dict(
        schema_version=1,
        measurement="development",
        speed_definition="Request rates include prompt processing and response transfer. Summed request seconds overlap under concurrency and are not job wall time or decode-only speed.",
        off=off,
        eagle3=eagle,
        comparison=dict(
            tasks=len(tasks),
            comparable_tasks=len(paired),
            same_reward=sum(p["same_reward"] for p in paired),
            off_only_passed=sum(p["off"][0]["reward"] == 1 and p["eagle3"][0]["reward"] == 0 for p in paired),
            eagle3_only_passed=sum(
                p["off"][0]["reward"] == 0 and p["eagle3"][0]["reward"] == 1 for p in paired
            ),
            job_speedup=ratio(off["job_wall_seconds"], eagle["job_wall_seconds"]),
            request_rate_ratio=ratio(
                eagle["requests"]["tokens_per_request_second"],
                off["requests"]["tokens_per_request_second"],
            ),
        ),
        tasks=pairs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(compare(parser.parse_args().directory), ensure_ascii=False, indent=2))
