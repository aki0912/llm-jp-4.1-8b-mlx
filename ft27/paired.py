"""Compare two real, two-way Harbor jobs in a single L4 session."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from urllib.request import urlopen

import run
from compare import bundle, check_running, pack, wait_for_retry
from pair_report import compare
from session import session
from models import PROFILES
from speed import draft_counters, draft_stats

HARBOR = run.ROOT / "venv/bin/harbor"
TASKS = run.PANEL[:2]
MODES = {"off": 0, "eagle3": 3}
# The server process is stopped before the next archive is read. Inference and
# control use separate channels. Only SSH stdin can request the next stage.
WORKER = """
import sys, subprocess
from speed import engine
print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip())
extra = {"profile": sys.argv[2]} if len(sys.argv) > 2 else {}
with engine('thinking', int(sys.argv[1]), 16384, {}, parallel=2, **extra):
    print('PAIR_READY', flush=True)
    if input() != 'stop':
        raise RuntimeError('Expected stop')
"""


def remote_cmd(profile=None):
    worker = ["python3", "-u", "-c", WORKER]
    profile_arg = " " + shlex.quote(profile) if profile else ""
    return (
        "mkdir ft27 && cd ft27 || exit 1; "
        "while read -r size k; do "
        'head -c "$size" | tar xf - && '
        + shlex.join(worker)
        + ' "$k"'
        + profile_arg
        + r"""; printf '\nPAIR_EXIT %d\n' "$?"; done"""
    )


def prepare(directory):
    images = run.prepare_tasks(run.ROOT / "ja", TASKS, directory / "tasks")
    run.save(directory / "job.json", run.harbor_config(directory, ["base"], TASKS, 1, 2))
    return images


def wait_event(reader, ssh, guard, timeout):
    end = time.monotonic() + timeout
    pending = b""
    while time.monotonic() < end:
        check_running(ssh, guard)
        *lines, pending = (pending + reader.read()).split(b"\n")
        for line in lines:
            if line == b"PAIR_READY" or line.startswith(b"PAIR_EXIT "):
                return line
        time.sleep(2)
    raise TimeoutError("No response from the Colab worker")


def score(directory, ssh, guard):
    with urlopen(f"http://127.0.0.1:{run.FORWARD}/v1/models", timeout=10) as response:
        if [m["id"] for m in json.load(response)["data"]] != ["base"]:
            raise RuntimeError("Unexpected model")
    requests = directory / "requests.jsonl"
    with run.bridge(run.LOCAL, run.FORWARD, ["base"], requests) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            probe = run.probe("base")
            run.save(directory / "probe.json", probe)
            requests.rename(directory / "warmup.jsonl")
            print(directory.name, "Harbor", probe, flush=True)
            before = draft_counters(f"http://127.0.0.1:{run.FORWARD}")
            env = dict(
                os.environ,
                VLLM_API_KEY="dummy",
                HARBOR_DISABLE_TELEMETRY="1",
                LITELLM_LOCAL_MODEL_COST_MAP="True",
            )
            with (
                (directory / "harbor.log").open("w") as log,
                run.process(
                    [HARBOR, "run", "-c", directory / "job.json"],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ) as proc,
            ):
                while proc.poll() is None:
                    check_running(ssh, guard)
                    time.sleep(3)
                if proc.returncode:
                    raise RuntimeError("Harbor failed")
        finally:
            server.shutdown()
    counters = draft_counters(f"http://127.0.0.1:{run.FORWARD}")
    run.save(directory / "draft.json", draft_stats(before, counters))
    report = run.summarize(directory / "harbor")
    run.save(directory / "summary.json", report)
    stats = report["candidates"]["openai/base"]
    print(directory.name, stats["scored"], "scored", stats["passed"], "passed", flush=True)
    if stats["development_pass_at_1"] is None or stats["trials_with_checks"] != len(TASKS):
        raise RuntimeError("Verify missing scores or verifier results")


def stage(directory, k, archive, ssh, guard, reader, profile=None):
    pack(
        directory,
        archive,
        bundle(),
        "L4",
        dict(
            base="thinking",
            draft=k,
            profile=profile,
            sampling=PROFILES.get(profile),
            context=16384,
            parallel=2,
            task_revision=run.TASK_REV,
            tasks=TASKS,
            gpu_memory=0.97,
        ),
    )
    print(directory, "starting", k, flush=True)
    with archive.open("rb") as data:
        ssh.stdin.write(f"{archive.stat().st_size} {k}\n".encode())
        shutil.copyfileobj(data, ssh.stdin)
        ssh.stdin.flush()
    if wait_event(reader, ssh, guard, 1200) != b"PAIR_READY":
        raise RuntimeError("vLLM startup failed")
    try:
        score(directory, ssh, guard)
    finally:
        ssh.stdin.write(b"stop\n")
        ssh.stdin.flush()
        if wait_event(reader, ssh, guard, 120) != b"PAIR_EXIT 0":
            raise RuntimeError("Worker failed")


def paired(folder, cu, profile=None):
    with tempfile.TemporaryDirectory() as tmp, session(folder, "L4", cu) as (name, guard):
        cmd = run.launch(name, Path(tmp) / "key", [], remote=remote_cmd(profile))
        log = folder / "vllm.log"
        with (
            log.open("wb") as out,
            log.open("rb") as reader,
            run.process(cmd, stdin=subprocess.PIPE, stdout=out, stderr=out) as ssh,
        ):
            for mode, k in MODES.items():
                directory = folder / mode
                attempt = 1
                while True:
                    try:
                        stage(directory, k, Path(tmp) / "bundle.tar", ssh, guard, reader, profile)
                        break
                    except Exception:
                        detail = traceback.format_exc()
                        (directory / "error.log").write_text(detail)
                        print(detail, flush=True)
                        wait_for_retry(folder, ssh, guard)
                        directory.rename(folder / f"{mode}-failed-{attempt}")
                        prepare(directory)
                        attempt += 1
            ssh.stdin.close()
            ssh.wait(timeout=45)
    run.save(folder / "comparison.json", compare(folder))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cu", type=float)
    parser.add_argument("--profile", choices=PROFILES)
    args = parser.parse_args()
    if args.cu is not None and not 0 < args.cu <= 10:
        parser.error("0 < CU <= 10")
    if subprocess.check_output([HARBOR, "--version"], text=True).strip() != "0.27.0":
        parser.error("Harbor 0.27.0 required")
    folder = run.ROOT / Path(tempfile.mkdtemp(prefix="pair-", dir=run.ROOT)).name
    print(folder, flush=True)
    run.save(folder / "sampling.json", dict(profile=args.profile, sampling=PROFILES.get(args.profile)))
    for mode in MODES:
        images = prepare(folder / mode)
    if args.cu is not None:
        for image in images:
            subprocess.run(["docker", "image", "inspect", image], check=True, stdout=subprocess.DEVNULL)
        paired(folder, args.cu, args.profile)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
