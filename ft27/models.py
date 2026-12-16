import json

# One parameter changes per contrast. The unmodified server remains available.
PROFILES = {
    "t0": {"temperature": 0.0},
    "t02": {"temperature": 0.2},
    "t06": {"temperature": 0.6},
    "t07": {"temperature": 0.7},
    "t1": {"temperature": 1.0},
    "t07-p90": {"temperature": 0.7, "top_p": 0.9},
    "t07-k20": {"temperature": 0.7, "top_k": 20},
    "t07-r105": {"temperature": 0.7, "repetition_penalty": 1.05},
}


def sampling_options(profile):
    if profile is None:
        return []
    return ["--override-generation-config", json.dumps(PROFILES[profile], separators=(",", ":"))]


BASES = {
    "interleaved-sft": (
        "llm-jp/llm-jp-4.1-8b-thinking-interleaved-sft",
        "9197df6cc00fb3293453100e18d093dc2338acbd",
    ),
    "thinking": ("llm-jp/llm-jp-4.1-8b-thinking", "7c19bc90e49b717381e4f474ee95964c05217a28"),
}


def speculation(base, k):
    if not k:
        return "off"
    method = "eagle3" if base == "thinking" else "ngram_gpu"
    return f"{method}:{k}"


def lora_options(ranks, parallel):
    opts = []
    if ranks:
        rank = next(r for r in (8, 16, 32, 64) if r >= max(ranks.values()))
        opts += [
            "--enable-lora",
            "--max-lora-rank",
            str(rank),
            "--max-loras",
            str(min(len(ranks), parallel)),
            "--max-cpu-loras",
            str(len(ranks)),
            "--lora-modules",
            *(f"{name}={name}" for name in ranks),
        ]
    return opts
