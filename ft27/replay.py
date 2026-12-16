"""Replay exact token IDs locally to estimate ngram_gpu verification work, not GPU time."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def replay(prompt, generated, k, low=2, high=5):
    """Emulate vLLM 0.31's longest suffix, first previous match and greedy verification."""
    adaptive = k == "adaptive"
    if not prompt or not generated or not (0 < low <= high and (adaptive or k > 0)):
        raise ValueError("Missing tokens or invalid n-gram parameters")
    ids = prompt + generated
    earliest = {}
    pos = len(prompt)
    indexed = 0
    counts = Counter(tokens=len(generated))
    # Prefill gives the first token without speculation. Next steps take the
    # matching draft prefix, then one verified token if generation continues.
    pos += 1
    counts.update(steps=1, terminal_draft=0)
    while pos < len(ids):
        while indexed < pos - 1:
            indexed += 1
            for n in range(low, min(indexed, high) + 1):
                earliest.setdefault(tuple(ids[indexed - n : indexed]), indexed)
        take = accepted = 0
        for n in range(min(high, pos), low - 1, -1):
            end = earliest.get(tuple(ids[pos - n : pos]))
            if end is not None:
                # Experimental policy: use only the suffix length known before verification.
                limit = min(6, 2 ** (n - 2)) if adaptive else k
                take = min(limit, pos - end, len(ids) - pos)
                while accepted < take and ids[end + accepted] == ids[pos + accepted]:
                    accepted += 1
                break
        counts.update(steps=1, drafted=take, accepted=accepted, proposals=int(take > 0))
        if pos + accepted == len(ids):
            counts["terminal_draft"] += 1
        pos += accepted + 1
    return counts


def summarize(traces, k, low, high):
    totals = Counter()
    by_task = {}
    for task, prompt, generated in traces:
        counts = replay(prompt, generated, k, low, high)
        totals.update(counts)
        by_task.setdefault(task, Counter()).update(counts)
    return dict(
        k=k,
        min_n=low,
        max_n=high,
        **totals,
        acceptance=totals["accepted"] / totals["drafted"] if totals["drafted"] else None,
        tokens_per_step=totals["tokens"] / totals["steps"],
        fewer_steps=1 - totals["steps"] / totals["tokens"],
        task_steps={task: v["steps"] for task, v in by_task.items()},
    )


def load(folder, suffix):
    protocol = json.loads((folder / "protocol.json").read_text())
    if protocol["do_sample"] is not False:
        raise ValueError("Only greedy trajectories are supported")
    runtime = protocol["runtime"]
    traces, hashes = [], {}
    for path in sorted(folder.glob("*/turn-*.json")):
        if path.parent.name.startswith("incomplete-") or not path.parent.name.endswith("-" + suffix):
            continue
        raw = path.read_bytes()
        data = json.loads(raw)
        inp, out = data["input"], data["generation"]["tokens"]
        if not all(type(t) is int and t >= 0 for t in inp + out):
            raise ValueError("Invalid token ID")
        hashes[path.relative_to(folder).as_posix()] = sha256(raw).hexdigest()
        traces.append((path.parent.name, inp, out))
    if not traces:
        raise ValueError("No matching saved turns")
    task_tokens = Counter()
    for task, _, tokens in traces:
        task_tokens[task] += len(tokens)
    return dict(
        measurement="offline_greedy_replay",
        date=protocol["date"],
        source={key: runtime[key] for key in ("device", "model", "revision", "dtype")},
        sha256=hashes,
        outputs=len(traces),
        task_tokens=dict(task_tokens),
        variants=[summarize(traces, k, low, 5) for low in (2, 3, 4) for k in (1, 2, 3, 4, 6)]
        + [summarize(traces, "adaptive", 2, 5)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--suffix", default="4096")
    args = parser.parse_args()
    print(json.dumps(load(args.folder, args.suffix), indent=2))
