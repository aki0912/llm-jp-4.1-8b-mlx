"""Colab GPU microbenchmark. No terminal commands from models are executed."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import re
import statistics
import subprocess
import time
from urllib.request import Request, urlopen

from models import BASES, PROFILES, speculation, lora_options, sampling_options

URL = "http://127.0.0.1:8000"
PROMPTS = [
    "注文記録を日付別に集計するPythonの関数とテストを作成してください。",
    "文字列のリストを重複なしで出現順に返す関数とテストを書いてください。",
    "CSVを読み、欠損値の数を列ごとに表示するプログラムを書いてください。",
    "辞書を二つ受け取って再帰的に結合する関数をPythonで実装してください。",
]


def fingerprint(ids):
    if not ids or not all(type(i) is int for i in ids):
        raise ValueError("Expected token IDs")
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def request(route, payload):
    req = Request(URL + "/v1/" + route, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    return urlopen(req, timeout=300)


def chat(text, tool=False, adapter="base", sampling=None):
    payload = dict(
        model=adapter,
        messages=[dict(role="user", content=text)],
        return_token_ids=True,
        **(sampling or {"temperature": 0}),
        max_tokens=1024 if tool else 1,
    )
    if tool:
        payload["tools"] = [
            dict(
                type="function",
                function=dict(
                    name="bash",
                    description="Execute bash.",
                    parameters=dict(
                        type="object", properties=dict(command=dict(type="string")), required=["command"]
                    ),
                ),
            )
        ]
    with request("chat/completions", payload) as res:
        result = json.load(res)
    if result["model"] != adapter:
        raise RuntimeError("Unexpected tool model")
    if not tool:
        return result["prompt_token_ids"]
    choice = result["choices"][0]
    functions = [call["function"] for call in choice["message"].get("tool_calls") or []]
    valid = 0
    for fn in functions:
        try:
            command = json.loads(fn["arguments"])["command"]
            valid += fn["name"] == "bash" and isinstance(command, str) and bool(command.strip())
        except (KeyError, ValueError, TypeError):
            pass
    return dict(
        valid_bash=valid > 0 and valid == len(functions),
        finish=choice["finish_reason"],
        input=fingerprint(result["prompt_token_ids"]),
        output=fingerprint(choice["token_ids"]),
    )


def generate(prompt, length, adapter="base", sampling=None):
    # Equal work in all modes. This fixed-length request is never used for scoring.
    payload = dict(
        model=adapter,
        prompt=prompt,
        add_special_tokens=False,
        max_tokens=length,
        stream=True,
        **(sampling or {"temperature": 0}),
        return_token_ids=True,
        ignore_eos=True,
    )
    ids = []
    started = time.perf_counter()
    first = last = initial = None
    with request("completions", payload) as res:
        for line in res:
            if not line.startswith(b"data:"):
                continue
            chunk = line[5:].strip()
            if chunk == b"[DONE]":
                break
            data = json.loads(chunk)
            if "error" in data:
                raise RuntimeError(data["error"])
            if data["model"] != adapter:
                raise RuntimeError("Unexpected completion model")
            for choice in data["choices"]:
                tokens = choice.get("token_ids") or []
                if tokens:
                    last = time.perf_counter()
                    if first is None:
                        first, initial = last, len(tokens)
                    ids.extend(tokens)
    if len(ids) != length or not first or last <= first:
        raise RuntimeError(f"Incomplete stream: {len(ids)}/{length}")
    return dict(
        input=fingerprint(prompt),
        output=fingerprint(ids),
        tokens=len(ids),
        ttft_ms=round(1000 * (first - started), 2),
        decode_tps=(length - initial) / (last - first),
    )


def draft_counters(url=URL):
    """Read vLLM 0.31's server-wide counters on a dedicated, idle VM."""
    totals = {}
    pattern = re.compile(
        r"^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total(?:\{.*\})?\s+([^\s]+)"
    )
    try:
        with urlopen(url + "/metrics", timeout=5) as response:
            for line in response:
                match = pattern.match(line.decode())
                if match:
                    name, count = match.groups()
                    totals[name] = totals.get(name, 0) + int(float(count))
    except (ValueError, OSError, OverflowError):
        return {}
    return totals


def draft_stats(start, end):
    keys = ("drafts", "draft_tokens", "accepted_tokens")
    if not all(k in start and k in end for k in keys):
        return None
    n, proposed, accepted = (end[k] - start[k] for k in keys)
    if n < 1 or proposed < 1 or not 0 <= accepted <= proposed:
        return None
    return dict(
        drafts=n,
        draft_tokens=proposed,
        accepted_tokens=accepted,
        acceptance=accepted / proposed,
        mean_acceptance_length=1 + accepted / n,
    )


def measure(concurrency, length, repeats, adapter, profile=None):
    count = len(PROMPTS) if profile else max(concurrency, min(repeats, len(PROMPTS)))
    inputs = [chat(text, adapter=adapter) for text in PROMPTS[:count]]
    samples, aggregate = [], []

    def sample(slot, size):
        params = None if profile is None else dict(PROFILES[profile], seed=1000 + slot)
        return generate(inputs[slot % count], size, adapter, params)

    with ThreadPoolExecutor(concurrency) as pool:
        list(pool.map(lambda slot: sample(slot, 32), range(count)))
        before = draft_counters()
        for index in range(repeats):
            slots = range(index * concurrency, (index + 1) * concurrency)
            start = time.perf_counter()
            batch = list(pool.map(lambda slot: sample(slot, length), slots))
            aggregate.append(concurrency * length / (time.perf_counter() - start))
            samples.extend(batch)
    return dict(
        concurrency=concurrency,
        profile=profile,
        draft_stats=draft_stats(before, draft_counters()),
        samples=samples,
        decode_tps=statistics.median(s["decode_tps"] for s in samples),
        total_tps=statistics.median(aggregate),
        ttft_ms=statistics.median(s["ttft_ms"] for s in samples),
    )


def compare(base, candidate):
    if base.get("profile") != candidate.get("profile"):
        raise ValueError("Sampling profiles differ")
    if base["concurrency"] != candidate["concurrency"]:
        raise ValueError("Concurrency mismatch")
    pairs = list(zip(base["samples"], candidate["samples"], strict=True))
    if not pairs or any(a["input"] != b["input"] or a["tokens"] != b["tokens"] for a, b in pairs):
        raise ValueError("Input or length mismatch")
    return dict(
        identical=sum(a["output"] == b["output"] for a, b in pairs),
        compared=len(pairs),
        decode_ratio=candidate["decode_tps"] / base["decode_tps"],
        total_ratio=candidate["total_tps"] / base["total_tps"],
    )


@contextmanager
def engine(base, k, context, ranks, parallel=4, profile=None):
    log = Path(f"{base}-k{k}.log")
    cmd = [
        "bash",
        "serve.sh",
        *BASES[base],
        speculation(base, k),
        "--max-model-len",
        str(context),
        "--max-num-seqs",
        str(parallel),
        *lora_options(ranks, parallel),
        *sampling_options(profile),
    ]
    import socket

    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            raise RuntimeError("Port 8000 already in use")
    env = os.environ.copy()
    # Reserve the same memory budget for both sides of the EAGLE-3 comparison.
    if base == "thinking" and context == 16384:
        env["FT27_SPEED_GPU_MEMORY"] = "0.97"
    with log.open("w") as out:
        proc = subprocess.Popen(cmd, start_new_session=True, stdout=out, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(480):
                if proc.poll() is not None:
                    raise RuntimeError(log.read_text(errors="replace")[-32768:])
                try:
                    with urlopen(URL + "/health", timeout=3) as resp:
                        if resp.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(log.name + "\n" + log.read_text(errors="replace")[-32768:])
            for line in log.read_text(errors="replace").splitlines():
                if any(
                    marker in line
                    for marker in (
                        "GPU KV cache size",
                        "Available KV cache memory",
                        "Graph capturing finished",
                        "Model loading took",
                        "Maximum concurrency for",
                    )
                ):
                    print("engine", base, k, line, flush=True)
            yield
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=BASES, default=["thinking"])
    parser.add_argument("--k", nargs="+", type=int, choices=range(1, 7), default=[3])
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES)
    parser.add_argument("--adapters", type=json.loads, default={})
    args = parser.parse_args()
    if args.profiles and len(set(args.profiles)) != len(args.profiles):
        parser.error("Duplicate profiles")
    if args.length < 32 or args.repeats < 1:
        parser.error("length >= 32 and repeats >= 1 required")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    print(gpu, flush=True)
    for model in args.models:
        references = {}
        for k in [0] + args.k:
            print("starting", model, k, flush=True)
            options = {"parallel": 2} if args.profiles else {}
            with engine(model, k, args.context, args.adapters, **options):
                for adapter in ["base", *args.adapters]:
                    for profile in args.profiles or [None]:
                        reference = references.get((adapter, profile))
                        settings = PROFILES[profile] if profile else {"temperature": 0}
                        probe = dict(settings, seed=999) if profile else None
                        tool = chat(
                            "bashツールで pwd を実行してください。",
                            tool=True,
                            adapter=adapter,
                            sampling=probe,
                        )
                        row = dict(
                            model=BASES[model],
                            profile=profile,
                            sampling=settings,
                            first_seed=1000 if profile else None,
                            adapter=adapter,
                            gpu=gpu,
                            k=k,
                            method=speculation(model, k),
                            tool=tool,
                            length=args.length,
                            repeats=args.repeats,
                            context=args.context,
                            batches=[],
                        )
                        for c in (2,) if profile else (1, 4):
                            result = measure(c, args.length, args.repeats, adapter, profile)
                            if reference:
                                result.update(compare(reference["batches"][len(row["batches"])], result))
                            print(
                                "metrics",
                                model,
                                k,
                                {x: v for x, v in result.items() if x != "samples"},
                                flush=True,
                            )
                            row["batches"].append(result)
                        if reference:
                            row["tool_match"] = reference["tool"] == tool and tool["valid_bash"]
                            row["all_match"] = row["tool_match"] and all(
                                b["identical"] == b["compared"] for b in row["batches"]
                            )
                        else:
                            references[adapter, profile] = row
                        print("FT27_RESULT", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
