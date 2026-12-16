import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "pair_report", Path(__file__).parents[1] / "ft27/pair_report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def setup_pair(tmp_path, reward=1):
    for name, seconds, tokens in (("off", 20, 100), ("eagle3", 10, 120)):
        rows = [dict(task="a", reward=1 if name == "off" else reward, seconds=seconds)]
        write(
            tmp_path / name / "summary.json",
            dict(job_wall_seconds=seconds, candidates={"openai/base": dict(trials=rows)}),
        )
        write(
            tmp_path / name / "requests.jsonl",
            dict(status=200, tokens=tokens, seconds=seconds / 2, prompt=50),
        )
    return tmp_path


def test_paired_scores_and_speed_definitions(tmp_path):
    result = report.compare(setup_pair(tmp_path, reward=0))
    assert result["comparison"] == dict(
        tasks=1,
        comparable_tasks=1,
        same_reward=0,
        off_only_passed=1,
        eagle3_only_passed=0,
        job_speedup=2,
        request_rate_ratio=2.4,
    )
    assert result["tasks"][0]["trial_speedup"] == 2
    assert result["eagle3"]["requests"]["tokens_per_request_second"] == 24


def test_missing_reward_is_unknown(tmp_path):
    result = report.compare(setup_pair(tmp_path, reward=None))
    assert result["comparison"]["comparable_tasks"] == 0
    assert result["tasks"][0]["same_reward"] is None
    assert result["tasks"][0]["trial_speedup"] is None


def test_duplicate_trial_is_not_paired(tmp_path):
    setup_pair(tmp_path)
    path = tmp_path / "off/summary.json"
    data = json.loads(path.read_text())
    data["candidates"]["openai/base"]["trials"] *= 2
    write(path, data)
    assert report.compare(tmp_path)["comparison"]["comparable_tasks"] == 0


def test_request_errors_and_missing_metrics(tmp_path):
    path = tmp_path / "requests.jsonl"
    rows = [
        dict(status=200, tokens=100, seconds=2, prompt=20),
        dict(status=200, tokens=None, seconds=2),
        dict(status=500, tokens=999, seconds=1),
        dict(status=200, tokens=3, seconds=0),
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows))
    result = report.request_stats(path)
    assert result["http_errors"] == 1
    assert result["measurements_missing"] == 2
    assert result["tokens_per_request_second"] == 50
    assert result["prompt_measurements_missing"] == 2
    assert report.request_stats(tmp_path / "missing")["tokens_per_request_second"] is None


def test_reject_multiple_models(tmp_path):
    setup_pair(tmp_path)
    path = tmp_path / "off/summary.json"
    write(path, dict(candidates={"a": {}, "b": {}}))
    with pytest.raises(ValueError):
        report.compare(tmp_path)


def test_overlap_excludes_idle_and_counts_concurrent_time_once():
    rows = [dict(start_monotonic=t, seconds=s, tokens=10) for t, s in [(10, 4), (12, 3), (19, 1)]]
    assert report.overlap_stats(rows) == dict(
        peak_requests=2, active_seconds=6, concurrent_seconds=2, tokens_per_active_second=5
    )
    assert report.overlap_stats([dict(seconds=1, tokens=1)]) is None


def test_profile_and_draft_stats(tmp_path):
    setup_pair(tmp_path)
    plan = dict(options=dict(profile="t07", sampling={"temperature": 0.7}))
    write(tmp_path / "off/plan.json", plan)
    with pytest.raises(ValueError, match="profiles"):
        report.compare(tmp_path)
    write(tmp_path / "eagle3/plan.json", plan)
    write(tmp_path / "eagle3/draft.json", {"acceptance": 0.4})
    result = report.compare(tmp_path)
    assert result["eagle3"]["draft_stats"]["acceptance"] == 0.4
    assert result["off"]["sampling"] == {"temperature": 0.7}
