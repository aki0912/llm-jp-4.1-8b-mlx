"""Run a public Japanese Terminal-Bench development panel from macOS."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
from urllib.request import urlopen

from models import BASES, PROFILES, speculation, lora_options, sampling_options
from relay import bridge, post
from report import summarize
from session import cli, session

HERE = Path(__file__).parent
ROOT = Path(".ft27")
TASK_REV = "e875363771d75d93d1cfd5c75dc860ac6ee16c72"
PANEL = [
    "cancel-async-tasks",
    "log-summary-date-ranges",
    "regex-log",
    "openssl-selfsigned-cert",
    "constraints-scheduling",
    "sparql-university",
    "fix-git",
    "large-scale-text-editing",
    "overfull-hbox",
    "polyglot-c-py",
]
FORWARD, LOCAL = 18093, 18092


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare_tasks(repo, names, dest):
    # Read only the selected files from the pinned git tree, ignoring worktree changes.
    dest.mkdir(parents=True, exist_ok=True)
    images = []
    for name in names:
        if name not in PANEL:
            raise ValueError(name)
        args = ["git", "-C", repo]
        prefix = "tasks/" + name + "/"
        tree = subprocess.check_output([*args, "ls-tree", "-r", TASK_REV, prefix], text=True)
        for line in tree.splitlines():
            meta, path = line.split("\t")
            mode, kind, oid = meta.split()
            if not path.startswith(prefix) or kind != "blob" or mode not in ("100644", "100755"):
                raise ValueError(path)
            rel = Path(path[len(prefix) :])
            if rel.parts[0] not in {"instruction.md", "task.toml", "environment", "tests"}:
                continue
            file = dest / name / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(subprocess.check_output([*args, "cat-file", "blob", oid]))
            file.chmod(int(mode, 8) & 0o777)
        spec = dest / name / "task.toml"
        raw = spec.read_text()
        if raw.count("[agent]\n") != 1:
            raise ValueError(name)
        spec.write_text(
            raw.replace(
                "[agent]\n", '[agent]\nnetwork_mode = "allowlist"\nallowed_hosts = ["host.docker.internal"]\n'
            )
        )
        images.append(tomllib.loads(spec.read_text())["environment"]["docker_image"])
    return images


def payload(adapters, base):
    files = {name: HERE / name for name in ("serve.sh", "colab-requirements.txt")}
    ranks = {}
    for pair in adapters:
        name, source = pair.split("=", 1)
        if (
            not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", name)
            or name in ranks
            or name in {"base", "draft", "runtime", "checksums"}
            or name.startswith("model-")
        ):
            raise ValueError(f"LoRA名を確認してください {name}")
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            file = Path(source) / filename
            if file.is_symlink() or not file.is_file():
                raise ValueError(f"{name} の {filename} が見つかりません")
            files[f"{name}/{filename}"] = file
        config = json.loads(files[f"{name}/adapter_config.json"].read_text())
        if (
            config["base_model_name_or_path"] != base
            or config["peft_type"] != "LORA"
            or config.get("modules_to_save")
            or config.get("rank_pattern")
            or not 1 <= config["r"] <= 64
        ):
            raise ValueError(f"未対応のベースまたはLoRA設定 {name}")
        ranks[name] = config["r"]
    return files, ranks


def server_args(args, ranks):
    opts = [
        *BASES[args.base],
        speculation(args.base, args.draft),
        "--max-model-len",
        str(args.context),
        "--max-num-seqs",
        str(args.parallel),
    ]
    opts += lora_options(ranks, args.parallel)
    opts += sampling_options(getattr(args, "profile", None))
    return opts


def harbor_config(directory, models, names, attempts, parallel):
    return dict(
        jobs_dir=str(directory),
        job_name="harbor",
        n_attempts=attempts,
        n_concurrent_trials=parallel,
        agents=[
            dict(
                name="mini-swe-agent",
                model_name="openai/" + name,
                override_timeout_sec=7200,
                model_api_format="openai_chat_completions",
                model_api_key_name="VLLM_API_KEY",
                base_url=f"http://host.docker.internal:{LOCAL}/v1",
                kwargs=dict(version="2.4.6"),
            )
            for name in models
        ],
        tasks=[dict(path=str(directory / "tasks" / name)) for name in names],
        environment=dict(type="docker", delete=True),
    )


def probe(model):
    tool = dict(
        name="bash",
        description="Execute a bash command.",
        parameters=dict(type="object", properties=dict(command=dict(type="string")), required=["command"]),
    )
    req = dict(
        model=model,
        messages=[dict(role="user", content="bashツールで pwd を実行してください。")],
        tools=[dict(type="function", function=tool)],
        temperature=0,
        max_tokens=1024,
    )
    status, body = post(LOCAL, json.dumps(req).encode())
    if status != 200:
        raise RuntimeError(f"probe {model} HTTP {status}")
    result = json.loads(body)
    calls = result["choices"][0]["message"].get("tool_calls") or []
    valid = 0
    for call in calls:
        fn = call["function"]
        try:
            command = json.loads(fn["arguments"])["command"]
            valid += fn["name"] == "bash" and isinstance(command, str) and bool(command.strip())
        except (ValueError, TypeError, KeyError):
            continue
    return dict(model=model, valid_bash=valid, calls=len(calls), tokens=result["usage"]["completion_tokens"])


@contextmanager
def process(cmd, **kwargs):
    child = subprocess.Popen(cmd, **kwargs)
    try:
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def speed_loop(opts):
    # Each frame contains one tar archive. Keep the SSH channel and the VM's caches
    # across retries, and never let a child read the next frame from stdin.
    return (
        "mkdir ft27 && cd ft27 || exit 1; "
        "while IFS= read -r size; do "
        'head -c "$size" | tar xf - && '
        + shlex.join(["python3", "-u", "speed.py", *opts])
        + r""" </dev/null; printf '\nFT27_DONE %d\n' "$?"; done"""
    )


def launch(name, key, opts, speed=False, hold=False, remote=None):
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", key], check=True)
    proxy = shlex.join([*cli(), "ssh", "--proxy-mode", "-s", name, "--identity", str(key)])
    command = ["python3", "-u", "speed.py"] if speed else ["bash", "serve.sh"]
    forward = [] if speed else ["-L", f"127.0.0.1:{FORWARD}:127.0.0.1:8000"]
    if remote is None:
        remote = (
            speed_loop(opts)
            if hold
            else "mkdir ft27 && cd ft27 && tar xf - && exec " + shlex.join(command + opts)
        )
    return [
        "ssh",
        "-T",
        "-i",
        key,
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"UserKnownHostsFile={key}.known",
        "-o",
        "ProxyCommand=" + proxy,
        *forward,
        "root@colab-runtime",
        remote,
    ]


def run_job(args, directory, files, plan, models):
    job = directory / "harbor"
    with (
        tempfile.TemporaryDirectory() as temp,
        bridge(LOCAL, FORWARD, models, directory / "requests.jsonl") as http,
    ):
        key = Path(temp) / "key"
        archive = Path(temp) / "payload.tar"
        checks = Path(temp) / "checksums"
        checks.write_text("".join(f"{h}  {p}\n" for p, h in plan["sha256"].items()))
        with tarfile.open(archive, "w", format=tarfile.GNU_FORMAT) as tar:
            for path, file in {**files, "checksums": checks}.items():
                tar.add(file, arcname=path, recursive=False)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        with (
            session(directory, args.gpu, args.cu) as (name, guard),
            archive.open("rb") as data,
            (directory / "vllm.log").open("a") as log,
            process(
                launch(name, key, plan["server"]), stdin=data, stdout=log, stderr=subprocess.STDOUT
            ) as ssh,
        ):

            def check():
                if guard.poll() is not None or ssh.poll() is not None:
                    raise RuntimeError(f"Colabの停止または切断。{directory} のログを確認してください")

            for _ in range(300):
                check()
                try:
                    with urlopen(f"http://127.0.0.1:{FORWARD}/v1/models", timeout=3) as response:
                        found = {m["id"] for m in json.load(response)["data"]}
                    if found != {"base", *models}:
                        raise RuntimeError(f"モデル名が一致しません {found}")
                    break
                except OSError:
                    time.sleep(3)
            else:
                raise TimeoutError("vLLM startup")
            with ThreadPoolExecutor(args.parallel) as pool:
                results = list(pool.map(probe, models))
            print("probe", results, flush=True)
            save(directory / "probe.json", results)
            if any(not r["valid_bash"] or r["valid_bash"] != r["calls"] for r in results):
                print("警告: bashの出力形式を probe.json で確認してください", flush=True)
            if args.probe_only:
                return
            check()
            env = dict(
                os.environ,
                VLLM_API_KEY="dummy",
                HARBOR_DISABLE_TELEMETRY="1",
                LITELLM_LOCAL_MODEL_COST_MAP="True",
            )
            with (
                (directory / "harbor.log").open("a") as out,
                process(
                    [args.harbor, "run", "-c", directory / "job.json"],
                    env=env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                ) as harbor,
            ):
                while harbor.poll() is None:
                    check()
                    time.sleep(3)
                if harbor.returncode:
                    raise RuntimeError(f"Harbor failed: {directory}/harbor.log")
        http.shutdown()
    if not (job / "result.json").is_file():
        raise RuntimeError("Harborの結果がありません")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=str)
    parser.add_argument("--tasks-repo", type=Path, default=ROOT / "ja")
    parser.add_argument("--harbor", type=Path, default=ROOT / "venv/bin/harbor")
    parser.add_argument("--tasks", nargs="+", choices=PANEL)
    parser.add_argument("--count", choices=[1, 2, 5, 10], type=int, default=2)
    parser.add_argument("--attempts", choices=[1, 3], type=int, default=1)
    parser.add_argument("--parallel", type=int, choices=range(1, 11), default=4)
    parser.add_argument("--gpu", choices=["L4", "A100", "H100", "G4"], default="A100")
    parser.add_argument("--context", choices=[8192, 16384, 32768, 65536], type=int, default=65536)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--draft", type=int, choices=[0, 1, 2, 3, 4, 5, 6], default=0)
    parser.add_argument("--base", choices=BASES, default="interleaved-sft")
    parser.add_argument("--lora", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--include-base", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--cu", type=float, help="Start a paid runtime with this approximate CU budget")
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.run_id):
        parser.error("run_idには半角英数字で始まる名前を指定してください")
    if args.cu is not None and not 0 < args.cu <= 100:
        parser.error("0 < CU <= 100")
    names = args.tasks or PANEL[: args.count]
    if len(set(names)) != len(names):
        parser.error("課題が重複しています")
    files, ranks = payload(args.lora, BASES[args.base][0])
    models = (["base"] if args.include_base or not ranks else []) + list(ranks)
    directory = ROOT / "runs" / args.run_id
    job = directory / "harbor"
    config = harbor_config(directory, models, names, args.attempts, args.parallel)
    plan = dict(
        gpu=args.gpu,
        server=server_args(args, ranks),
        tasks_revision=TASK_REV,
        sha256={k: digest(v) for k, v in files.items()},
        probe_only=args.probe_only,
        job=config,
    )
    manifest = directory / "plan.json"
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        parser.error("同じ名前の実験と条件が異なります。別のrun_idを指定してください")
    print(args.run_id, args.gpu, models, names, "attempts", args.attempts, flush=True)
    if (job / "result.json").exists():
        summary = summarize(job)
        if all(c["completed"] == c["expected"] for c in summary["candidates"].values()):
            save(directory / "summary.json", summary)
            if any(c["development_pass_at_1"] is None for c in summary["candidates"].values()):
                raise SystemExit("採点不能な試行があります。summary.json を確認してください")
            print("完了済み", directory / "summary.json")
            return
    if subprocess.check_output([args.harbor, "--version"], text=True).strip() != "0.27.0":
        parser.error("Harbor 0.27.0 が必要です")
    images = prepare_tasks(args.tasks_repo, names, directory / "tasks")
    save(manifest, plan)
    save(directory / "job.json", config)
    if args.cu is None:
        print("事前確認のみ。Colabは起動しません。", manifest)
        return
    if not args.probe_only:
        for image in images:
            if subprocess.run(["docker", "image", "inspect", image], stdout=subprocess.DEVNULL).returncode:
                subprocess.run(["docker", "pull", "--platform", "linux/amd64", image], check=True)
    try:
        run_job(args, directory, files, plan, models)
    finally:
        if (job / "config.json").exists():
            summary = summarize(job)
            save(directory / "summary.json", summary)
            for model, stats in summary["candidates"].items():
                print(
                    model,
                    stats["scored"],
                    "/",
                    stats["expected"],
                    "dev Pass@1",
                    stats["development_pass_at_1"],
                    flush=True,
                )
    if not args.probe_only and any(
        c["development_pass_at_1"] is None for c in summary["candidates"].values()
    ):
        raise SystemExit("欠測あり。summary.json を確認してください")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
