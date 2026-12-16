import json
from pathlib import Path
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "ft27"))
import run
import relay
import session
import speed
import notebook
import replay
import compare
import tuning

sys.path.pop(0)


def test_plan(tmp_path):
    cfg = run.harbor_config(tmp_path, ["base", "adapter"], run.PANEL[:2], 3, 4)
    assert len(cfg["tasks"]) == 2 and cfg["n_attempts"] == 3
    assert cfg["n_concurrent_trials"] == 4
    assert [a["model_name"] for a in cfg["agents"]] == ["openai/base", "openai/adapter"]
    for agent in cfg["agents"]:
        assert agent["name"] == "mini-swe-agent"
        assert agent["override_timeout_sec"] == 7200 and agent["kwargs"] == {"version": "2.4.6"}
        assert not (agent.keys() & {"temperature", "max_tokens", "top_p"})


def test_transfer_only_adapter_files(tmp_path):
    config = dict(base_model_name_or_path="test", peft_type="LORA", r=8)
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    (tmp_path / "adapter_model.safetensors").write_bytes(b"test")
    (tmp_path / "notes").write_text("private")
    files, ranks = run.payload([f"a={tmp_path}"], "test")
    assert ranks == {"a": 8}
    assert set(files) == {
        "serve.sh",
        "colab-requirements.txt",
        "a/adapter_config.json",
        "a/adapter_model.safetensors",
    }
    with pytest.raises(ValueError):
        run.payload([f"a={tmp_path}"], "different")
    for invalid in ("base", "a/b", "a b", "a;cmd"):
        with pytest.raises(ValueError):
            run.payload([f"{invalid}={tmp_path}"], "test")
    with pytest.raises(ValueError):
        run.payload([f"a={tmp_path}"] * 2, "test")


def test_budget():
    assert not session.limit_reached(10, 1000, 10, 2)
    assert session.limit_reached(10, 3500, 10, 0)
    assert session.limit_reached(10, 10, 10, 9.9)


def test_bridge(tmp_path, monkeypatch):
    raw = b'{"model":"adapter","messages":[]}'
    received = []
    response = b'{"model":"adapter","usage":{"completion_tokens":2}}'
    send = relay.post

    def fake(port, body):
        received.append((port, body))
        return 200, response

    monkeypatch.setattr(relay, "post", fake)
    with relay.bridge(0, 1234, ["adapter"], tmp_path / "stats") as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assert send(server.server_port, raw) == (200, response)
            assert send(server.server_port, b'{"model":"bad"}')[0] == 400
            assert received == [(1234, raw)]
        finally:
            server.shutdown()
    assert json.loads((tmp_path / "stats").read_text())["tokens"] == 2


def test_speculation_preserves_model_and_harbor_inputs():
    from types import SimpleNamespace

    for base, method in (("thinking", "eagle3"), ("interleaved-sft", "ngram_gpu")):
        args = SimpleNamespace(base=base, draft=0, context=65536, parallel=4)
        off = run.server_args(args, {})
        args.draft = 3
        on = run.server_args(args, {})
        assert off[:2] == on[:2] == list(run.BASES[base])
        assert off[2] == "off" and on[2] == method + ":3"
        assert off[3:] == on[3:] == ["--max-model-len", "65536", "--max-num-seqs", "4"]


def test_speed_match_with_multitoken_chunks(monkeypatch):
    import io

    events = [
        {"model": "base", "choices": [{"token_ids": []}]},
        {"model": "base", "choices": [{"token_ids": [1, 2]}]},
        {"model": "base", "choices": [{"token_ids": [3, 4, 5]}]},
    ]
    body = "".join("data: " + json.dumps(e) + "\n" for e in events) + "data: [DONE]\n"
    monkeypatch.setattr(speed, "request", lambda *_: io.BytesIO(body.encode()))
    times = iter([0, 1, 1.5])
    monkeypatch.setattr(speed.time, "perf_counter", lambda: next(times))
    sample = speed.generate([10, 20], 5)
    assert sample["decode_tps"] == 6 and sample["ttft_ms"] == 1000
    assert sample["output"] == speed.fingerprint([1, 2, 3, 4, 5])
    baseline = dict(concurrency=1, samples=[sample], decode_tps=6, total_tps=5)
    candidate = dict(baseline, decode_tps=9, total_tps=6)
    result = speed.compare(baseline, candidate)
    assert result == dict(compared=1, identical=1, decode_ratio=1.5, total_ratio=1.2)
    candidate["samples"] = [dict(sample, output="other")]
    assert speed.compare(baseline, candidate)["identical"] == 0
    candidate["samples"] = [dict(sample, input="other")]
    with pytest.raises(ValueError):
        speed.compare(baseline, candidate)


def test_partial_speed_results(tmp_path):
    log = tmp_path / "speed.log"
    log.write_text('starting thinking 0\nFT27_RESULT {"k":0}\nFT27_RESULT {"k":3}\nFT27_RESULT {"k":')
    assert compare.results(log) == [{"k": 0}, {"k": 3}]


def test_notebook_matches_scripts():
    path = run.HERE / "speed.ipynb"
    actual = json.loads(path.read_text())
    assert actual == notebook.build()
    for cell in actual["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "speed.ipynb", "exec")


@pytest.mark.parametrize(
    "profiles", [[], ["t0", "t02", "t06", "t07", "t1", "t07-p90", "t07-k20", "t07-r105"]]
)
def test_paired_speed_sweep(monkeypatch, capsys, profiles):
    import io
    from contextlib import contextmanager

    modes = []
    requests = []

    @contextmanager
    def fake_engine(model, k, context, ranks, parallel=4):
        assert parallel == (2 if profiles else 4)
        assert context == 65536
        assert ranks == {"a": 16, "b": 8}
        modes.append((model, k))
        yield

    def api(route, payload):
        model = payload["model"]
        requests.append((route, payload))
        if route == "chat/completions":
            tool = dict(function=dict(name="bash", arguments=json.dumps(dict(command="pwd"))))
            choice = dict(token_ids=[7, 8], finish_reason="tool_calls", message=dict(tool_calls=[tool]))
            result = dict(model=model, prompt_token_ids=[1, 5], choices=[choice])
            return io.BytesIO(json.dumps(result).encode())
        assert route == "completions" and payload["stream"] and payload["return_token_ids"]
        # Only b changes, so the base and a must still match their own references.
        token = 4 if model == "b" and modes[-1][1] else 1
        ids = [token] * (payload["max_tokens"] // 2)
        chunk = json.dumps(dict(model=model, choices=[dict(token_ids=ids)]))
        return io.BytesIO((("data: " + chunk + "\n") * 2 + "data: [DONE]\n").encode())

    monkeypatch.setattr(speed, "engine", fake_engine)
    monkeypatch.setattr(speed, "draft_counters", lambda: {})
    monkeypatch.setattr(speed, "request", api)
    monkeypatch.setattr(speed.subprocess, "check_output", lambda *a, **kw: "mock")
    argv = ["speed.py", "--adapters", '{"a":16,"b":8}']
    if profiles:
        argv += ["--profiles", *profiles, "--repeats", "4"]
    monkeypatch.setattr(sys, "argv", argv)
    speed.main()
    rows = [
        json.loads(line.split(" ", 1)[1])
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("FT27_RESULT ")
    ]
    assert modes == [("thinking", 0), ("thinking", 3)]
    if profiles:
        assert len(rows) == 6 * len(profiles)
        midpoint = len(requests) // 2

        def normalize(group):
            return sorted(json.dumps(req, sort_keys=True) for req in group)

        assert normalize(requests[:midpoint]) == normalize(requests[midpoint:])
        assert len(requests) == len(rows) * 17
        for i, row in enumerate(rows):
            settings = speed.PROFILES[profiles[i % len(profiles)]]
            assert row["sampling"] == settings
            (batch,) = row["batches"]
            assert batch["concurrency"] == 2 and len(batch["samples"]) == 8
            if row["k"]:
                assert batch["compared"] == 8
                assert row["all_match"] == (row["adapter"] != "b")
            group = requests[17 * i : 17 * (i + 1)]
            assert group[0][1]["seed"] == 999
            for _, payload in [group[0], *group[5:]]:
                assert settings.items() <= payload.items()
            assert sorted(req["seed"] for _, req in group[-8:]) == list(range(1000, 1008))
        return
    assert len(rows) == 6
    assert [r["all_match"] for r in rows[3:]] == [True, True, False]
    assert [batch["compared"] for batch in rows[3]["batches"]] == [3, 12]


def test_draft_metrics_are_deltas(monkeypatch):
    import io

    metrics = b"""
vllm:spec_decode_num_drafts_total{engine="0",model_name="base"} 1.0e2
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="base"} 300
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="base"} 140
vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 100
"""
    monkeypatch.setattr(speed, "urlopen", lambda *_a, **_kw: io.BytesIO(metrics))
    before = speed.draft_counters()
    assert before == dict(drafts=100, draft_tokens=300, accepted_tokens=140)
    assert speed.draft_stats(before, before) is None
    assert speed.draft_stats({}, before) is None
    new = dict(drafts=110, draft_tokens=330, accepted_tokens=155)
    stats = speed.draft_stats(before, new)
    assert stats["acceptance"] == 0.5 and stats["mean_acceptance_length"] == 2.5


def test_replay_matches_direct_prefix_search():
    from random import Random

    rng = Random(44)
    for _ in range(150):
        prompt = [rng.randrange(4) for _ in range(rng.randrange(1, 20))]
        output = [rng.randrange(4) for _ in range(rng.randrange(1, 60))]
        k = rng.choice([1, 2, 3, 4, 5, 6, "adaptive"])
        total = replay.replay(prompt, output, k)
        prefix = prompt + output[:1]
        tail = output[1:]
        steps = 1
        accepted = drafted = 0
        while tail:
            proposal = []
            for n in range(min(5, len(prefix)), 1, -1):
                loc = bytes(prefix).find(bytes(prefix[-n:]), 0, len(prefix) - 1)
                if loc >= 0:
                    cap = {2: 1, 3: 2, 4: 4, 5: 6}[n] if k == "adaptive" else k
                    proposal = prefix[loc + n : loc + n + min(len(tail), cap)]
                    break
            take = 0
            drafted += len(proposal)
            for left, right in zip(proposal, tail):
                if left != right:
                    break
                take += 1
            accepted += take
            prefix += tail[: take + 1]
            tail = tail[take + 1 :]
            steps += 1
        assert (total["steps"], total["accepted"], total["drafted"]) == (steps, accepted, drafted)
        assert steps + accepted - total["terminal_draft"] == len(output)


def test_hold_retries_on_same_connection(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import time

    folder = tmp_path / "local"
    folder.mkdir()
    source = folder / "speed.py"
    source.write_text("from pathlib import Path\nPath('cache').touch()\nprint('FT27_RESULT {}')\nexit(1)\n")
    files = {"speed.py": source}
    archive = folder / "input.tar"
    compare.pack(folder, archive, files, "L4", [])
    original = json.loads((folder / "plan.json").read_text())
    monkeypatch.chdir(tmp_path)
    deadline = time.monotonic() + 10

    def tick(seconds):
        assert time.monotonic() < deadline, (folder / "speed.log").read_text()
        if (folder / "waiting").exists():
            assert json.loads((folder / "speed.partial.json").read_text()) == [{}]
            source.write_text(
                "from pathlib import Path\nassert Path('cache').exists()\nprint('FT27_RESULT {\\\"k\\\":3}')\n"
            )
            (folder / "retry").touch()
        threading.Event().wait(0.02)

    monkeypatch.setattr(compare.time, "sleep", tick)
    guard = SimpleNamespace(poll=lambda: None)
    cmd = ["bash", "-c", run.speed_loop([])]
    rows = compare.held_run(folder, archive, files, "L4", [], cmd, guard, 1)
    assert rows == [{"k": 3}]
    assert json.loads((folder / "speed.json").read_text()) == rows
    assert json.loads((folder / "attempt-1" / "plan.json").read_text()) == original
    assert json.loads((folder / "plan.json").read_text()) != original
    assert not (folder / "waiting").exists()
    assert not (folder / "retry").exists()


@pytest.mark.parametrize("reason", ["release", "guard", "ssh"])
def test_hold_stops(tmp_path, reason):
    from types import SimpleNamespace

    if reason == "release":
        (tmp_path / "release").touch()
    guard = SimpleNamespace(poll=lambda: 0 if reason == "guard" else None)
    ssh = SimpleNamespace(poll=lambda: 1 if reason == "ssh" else None)
    with pytest.raises(RuntimeError):
        compare.wait_for_retry(tmp_path, ssh, guard)
    assert not (tmp_path / "waiting").exists()


def test_profile_override():
    from types import SimpleNamespace

    args = SimpleNamespace(base="thinking", draft=3, context=16384, parallel=2, profile="t07-p90")
    opts = run.server_args(args, {})
    assert opts[-2] == "--override-generation-config"
    assert json.loads(opts[-1]) == {"temperature": 0.7, "top_p": 0.9}
    with pytest.raises(ValueError, match="profiles"):
        speed.compare({"profile": "t02"}, {"profile": "t1"})


def test_tuning_tables():
    pair = json.loads((run.HERE / "l4-paired.json").read_text())
    rows = list(tuning.task_rows(pair))
    assert [row[2:4] for row in rows] == [("0/2", "6/8"), ("0/2", "1/8")]
    assert [row[8] for row in rows] == [1, 1]
    for mode in ("off", "eagle3"):
        record = pair[mode]
        record["score"]["trials"] = record.pop("trials")
        record["profile"] = "t07"
    pair["off"]["score"]["scored"] = 1
    pair["eagle3"]["draft_stats"] = {"acceptance": 0.51}
    off, eagle = tuning.task_rows(pair)
    assert off[:3] == ("t07", "off", "欠測")
    assert eagle[-1] == "0.51"
