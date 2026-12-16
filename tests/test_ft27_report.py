import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("ft27_report", Path(__file__).parents[1] / "ft27/report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def job(tmp_path):
    write(
        tmp_path / "config.json",
        {
            "tasks": [{"path": "tasks/one"}],
            "agents": [{"model_name": "openai/a"}, {"model_name": "openai/b"}],
            "n_attempts": 1,
        },
    )
    return tmp_path


def trial(job, name, model="openai/a", reward=1, valid=True, finished=True, exception=None):
    write(
        job / name / "result.json",
        {
            "config": {"agent": {"model_name": model}, "task": {"path": "tasks/one"}},
            "reward_valid": valid,
            "verifier_result": {"rewards": {"reward": reward}},
            "started_at": "2026-01-01T00:00:00Z",
            "finished_at": "2026-01-01T00:00:04Z" if finished else None,
            "agent_result": {"n_output_tokens": 20},
            "exception_info": exception,
        },
    )


def test_missing_is_unknown_and_tool_calls_are_observed(job):
    trial(job, "one")
    write(
        job / "one/agent/mini-swe-agent.trajectory.json",
        {"messages": [{"role": "assistant", "tool_calls": [{"id": "1"}]}]},
    )
    write(job / "one/verifier/ctrf.json", {"results": {"summary": {"passed": 2, "tests": 2}}})
    candidates = report.summarize(job)["candidates"]
    a, b = candidates["openai/a"], candidates["openai/b"]
    assert a["development_pass_at_1"] == 1
    assert a["tool_calls"] == 1
    assert a["checks_passed"] == a["checks_total"] == 2
    assert a["trial_seconds"] == 4
    assert a["output_tokens"] == 20
    assert b["missing"] == 1
    assert b["development_pass_at_1"] is None


@pytest.mark.parametrize(
    "kwargs", [{"valid": False}, {"finished": False}, {"reward": None}, {"reward": True}]
)
def test_invalid_and_unfinished_rewards_do_not_count(job, kwargs):
    trial(job, "one", **kwargs)
    a = report.summarize(job)["candidates"]["openai/a"]
    assert a["passed"] == a["scored"] == 0
    assert a["unscored"] == 1
    assert a["development_pass_at_1"] is None


def test_valid_verifier_failure_and_exception_are_both_reported(job):
    trial(job, "one", reward=0, exception={"exception_type": "NonZeroAgentExitCodeError"})
    a = report.summarize(job)["candidates"]["openai/a"]
    assert a["development_pass_at_1"] == 0
    assert a["exceptions"] == {"NonZeroAgentExitCodeError": 1}
    assert a["trajectories_missing"] == 1


def test_duplicate_cannot_hide_missing_trial(job):
    trial(job, "one")
    trial(job, "duplicate")
    a = report.summarize(job)["candidates"]["openai/a"]
    assert a["extra_trials"] == 1
    assert a["development_pass_at_1"] is None


def test_repeated_attempts_average_all_rewards(job):
    config = json.loads((job / "config.json").read_text())
    config["n_attempts"] = 2
    write(job / "config.json", config)
    trial(job, "one", reward=1)
    trial(job, "two", reward=0)
    a = report.summarize(job)["candidates"]["openai/a"]
    assert a["expected"] == 2
    assert a["development_pass_at_1"] == 0.5


@pytest.mark.parametrize("error", ["APIConnectionError", "EnvironmentBuildError", "AgentSetupError"])
def test_infrastructure_zero_is_unscored(job, error):
    trial(job, "one", reward=0, exception={"exception_type": error})
    a = report.summarize(job)["candidates"]["openai/a"]
    assert a["development_pass_at_1"] is None
    assert a["scored"] == 0
    assert a["infrastructure_errors"] == 1


@pytest.mark.parametrize("error", ["ContextWindowExceededError", "RepeatedFormatError", "AgentTimeoutError"])
def test_model_failures_remain_scored(job, error):
    trial(job, "one", reward=0, exception={"exception_type": error})
    assert report.summarize(job)["candidates"]["openai/a"]["development_pass_at_1"] == 0
