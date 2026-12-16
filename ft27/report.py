"""Summarize one Harbor job without treating missing rewards as failures."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path


def _read(path):
    return json.loads(path.read_text())


def _seconds(record):
    try:
        start = datetime.fromisoformat(record["started_at"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(record["finished_at"].replace("Z", "+00:00"))
        return max(0, (end - start).total_seconds())
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _task(task):
    return task.get("name") or Path(task["path"]).name


def summarize(job_dir: Path) -> dict:
    """Return development scores, coverage, diagnostics, and trial measurements.

    Valid verifier rewards remain scored even when the agent reports an error.
    An absent, unfinished, invalid, or duplicate trial makes the score unknown.
    Dataset-based jobs must first be expanded into explicit tasks.
    """
    job_dir = Path(job_dir)
    config = _read(job_dir / "config.json")
    if config.get("datasets"):
        raise ValueError("Expected explicit tasks, expand datasets before reporting")
    tasks = [_task(t) for t in config["tasks"]]
    models = [a["model_name"] for a in config["agents"]]
    attempts = config.get("n_attempts", 1)
    if not tasks or len(set(tasks)) != len(tasks) or len(set(models)) != len(models):
        raise ValueError("Task and model names must be nonempty and unique")
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError("n_attempts must be positive")
    candidates = {}
    for model in models:
        candidates[model] = dict(
            expected=len(tasks) * attempts,
            observed=0,
            completed=0,
            scored=0,
            passed=0,
            missing=0,
            unscored=0,
            extra_trials=0,
            development_pass_at_1=None,
            exceptions={},
            checks_passed=0,
            checks_total=0,
            trials_with_checks=0,
            tool_calls=0,
            trials_with_tool_calls=0,
            trials_without_tool_calls=0,
            trajectories_missing=0,
            infrastructure_errors=0,
            output_tokens=0,
            output_tokens_missing=0,
            trial_seconds=0.0,
            duration_missing=0,
            trials=[],
        )
    by_slot = defaultdict(list)
    warnings = []
    for directory in sorted(p for p in job_dir.iterdir() if p.is_dir()):
        result_path = directory / "result.json"
        try:
            result = _read(result_path) if result_path.exists() else {}
            trial_config = result.get("config") or _read(directory / "config.json")
            model = trial_config["agent"]["model_name"]
            task = _task(trial_config["task"])
            if model not in candidates or task not in tasks:
                warnings.append(f"Unexpected trial {directory.name}")
                continue
        except (OSError, ValueError, KeyError, TypeError):
            warnings.append(f"Unreadable trial {directory.name}")
            continue
        row = dict(
            trial=directory.name,
            task=task,
            finished=bool(result.get("finished_at")),
            reward=None,
            exception=None,
            infrastructure_error=False,
            seconds=_seconds(result),
            output_tokens=None,
            tool_calls=None,
            checks=None,
        )
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        reward = rewards.get("reward")
        if (
            row["finished"]
            and result.get("reward_valid") is True
            and type(reward) in (float, int)
            and reward in (0, 1)
        ):
            row["reward"] = reward
        exception = result.get("exception_info")
        if exception:
            row["exception"] = exception.get("exception_type", "UnknownError")
        row["output_tokens"] = (result.get("agent_result") or {}).get("n_output_tokens")
        trajectory = {}
        try:
            trajectory = _read(directory / "agent/mini-swe-agent.trajectory.json")
            row["tool_calls"] = sum(
                len(m.get("tool_calls") or [])
                for m in trajectory.get("messages", [])
                if m.get("role") == "assistant"
            )
        except (OSError, ValueError, TypeError):
            pass
        try:
            checks = _read(directory / "verifier/ctrf.json")["results"]["summary"]
            row["checks"] = {"passed": checks["passed"], "total": checks["tests"]}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        # Harbor can synthesize a zero reward after an infrastructure failure.
        row["agent_exit"] = trajectory.get("info", {}).get("exit_status")
        signals = json.dumps(exception or {}).lower()
        signals += " " + str(trajectory.get("info", {}).get("exit_status", "")).lower()
        infrastructure = (
            "connectionerror",
            "connecterror",
            "connection refused",
            "connection reset",
            "apiconnectionerror",
            "authenticationerror",
            "agentauthenticationerror",
            "environmentbuilderror",
            "environmentstart",
            "dockererror",
            "agentsetuperror",
            "agentinstallerror",
            "verifiertimeout",
            "rewardfilenotfound",
            "rewardfileempty",
            "ratelimiterror",
            "serviceunavailable",
            "internalservererror",
        )
        if any(marker in signals for marker in infrastructure):
            row["infrastructure_error"] = True
            row["reward"] = None
        by_slot[model, task].append(row)
    for model, summary in candidates.items():
        errors = Counter()
        complete_coverage = True
        for task in tasks:
            rows = by_slot[model, task]
            summary["missing"] += max(0, attempts - len(rows))
            summary["extra_trials"] += max(0, len(rows) - attempts)
            if len(rows) != attempts:
                complete_coverage = False
            for row in rows:
                summary["trials"].append(row)
                summary["observed"] += 1
                summary["infrastructure_errors"] += row["infrastructure_error"]
                summary["completed"] += row["finished"]
                if row["reward"] is None:
                    summary["unscored"] += 1
                    complete_coverage = False
                else:
                    summary["scored"] += 1
                    summary["passed"] += row["reward"] == 1
                if row["exception"]:
                    errors[row["exception"]] += 1
                if row["seconds"] is None:
                    summary["duration_missing"] += 1
                else:
                    summary["trial_seconds"] += row["seconds"]
                if row["output_tokens"] is None:
                    summary["output_tokens_missing"] += 1
                else:
                    summary["output_tokens"] += row["output_tokens"]
                if row["tool_calls"] is None:
                    summary["trajectories_missing"] += 1
                else:
                    summary["tool_calls"] += row["tool_calls"]
                    summary["trials_with_tool_calls"] += row["tool_calls"] > 0
                    summary["trials_without_tool_calls"] += row["tool_calls"] == 0
                if row["checks"]:
                    summary["trials_with_checks"] += 1
                    summary["checks_passed"] += row["checks"]["passed"]
                    summary["checks_total"] += row["checks"]["total"]
        summary["exceptions"] = dict(errors)
        if complete_coverage:
            summary["development_pass_at_1"] = summary["passed"] / summary["expected"]
    try:
        wall_seconds = _seconds(_read(job_dir / "result.json"))
    except (OSError, ValueError):
        wall_seconds = None
    return {
        "schema_version": 1,
        "measurement": "development",
        "job_wall_seconds": wall_seconds,
        "n_tasks": len(tasks),
        "n_attempts": attempts,
        "candidates": candidates,
        "warnings": warnings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", type=Path)
    print(json.dumps(summarize(parser.parse_args().job_dir), ensure_ascii=False, indent=2))
