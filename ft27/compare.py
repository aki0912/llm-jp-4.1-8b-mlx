"""Run paired GPU speed checks inside a single, automatically released Colab VM."""

import argparse
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

from run import HERE, ROOT, digest, launch, process, save, payload
from models import BASES, PROFILES
from session import session


def bundle():
    return {name: HERE / name for name in ("speed.py", "models.py", "serve.sh", "colab-requirements.txt")}


def results(log):
    rows = []
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("FT27_RESULT "):
            try:
                rows.append(json.loads(line.split(" ", 1)[1]))
            except json.JSONDecodeError:
                # The SSH connection can close mid-record.
                continue
    return rows


def pack(folder, archive, files, gpu, opts):
    hashes = {name: digest(path) for name, path in files.items()}
    save(folder / "plan.json", dict(gpu=gpu, options=opts, sha256=hashes))
    checksums = archive.with_name("checksums")
    checksums.write_text("".join(f"{h}  {n}\n" for n, h in hashes.items()))
    with tarfile.open(archive, "w", format=tarfile.GNU_FORMAT) as tar:
        for name, path in {**files, "checksums": checksums}.items():
            tar.add(path, arcname=name, recursive=False)


def check_running(ssh, guard):
    if guard.poll() is not None:
        raise RuntimeError("CU監視またはセッションが終了しました")
    if ssh.poll() is not None:
        raise RuntimeError("Colabとの接続が終了しました")


def wait_for_retry(folder, ssh, guard):
    waiting = folder / "waiting"
    retry = folder / "retry"
    retry.unlink(missing_ok=True)
    waiting.touch()
    print(f"測定失敗。GPUを保持中です。再試行は {retry}、終了は {folder / 'release'} を作成", flush=True)
    try:
        while True:
            check_running(ssh, guard)
            if (folder / "release").exists():
                raise RuntimeError("再測定を中止しました")
            if retry.exists():
                retry.unlink()
                return
            time.sleep(2)
    finally:
        waiting.unlink(missing_ok=True)


def held_run(folder, archive, files, gpu, opts, cmd, guard, expected):
    log = folder / "speed.log"
    attempt = 1
    with log.open("ab") as out, process(cmd, stdin=subprocess.PIPE, stdout=out, stderr=out) as ssh:
        while True:
            check_running(ssh, guard)
            with archive.open("rb") as data:
                ssh.stdin.write(f"{archive.stat().st_size}\n".encode())
                shutil.copyfileobj(data, ssh.stdin)
                ssh.stdin.flush()
            with log.open("rb") as reader:
                pending = b""
                while True:
                    check_running(ssh, guard)
                    *lines, pending = (pending + reader.read()).split(b"\n")
                    done = next((line for line in lines if line.startswith(b"FT27_DONE ")), None)
                    if done is not None:
                        break
                    time.sleep(2)
            rows = results(log)
            if done == b"FT27_DONE 0" and len(rows) == expected:
                save(folder / "speed.json", rows)
                ssh.stdin.close()
                ssh.wait(timeout=30)
                return rows
            save(folder / "speed.partial.json", rows)
            wait_for_retry(folder, ssh, guard)
            previous = folder / f"attempt-{attempt}"
            previous.mkdir()
            shutil.copyfile(log, previous / log.name)
            for filename in ("plan.json", "speed.partial.json"):
                (folder / filename).rename(previous / filename)
            pack(folder, archive, files, gpu, opts)
            out.truncate(0)
            attempt += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=["G4", "L4", "H100", "A100"], required=True)
    parser.add_argument("--high-mem", action="store_true")
    parser.add_argument("--cu", type=float, required=True)
    parser.add_argument("--context", type=int, choices=[16384, 32768, 65536])
    parser.add_argument("--k", nargs="+", type=int, choices=range(1, 7), default=[3])
    parser.add_argument("--profiles", nargs="+", choices=PROFILES)
    parser.add_argument("--both", action="store_true")
    parser.add_argument(
        "--hold-on-error", action="store_true", help="測定失敗時にCUを監視しながら同じGPUで再試行を待つ"
    )
    parser.add_argument("--base", choices=BASES, default="thinking")
    parser.add_argument("--lora", action="append", default=[], metavar="NAME=DIR")
    args = parser.parse_args()
    if args.profiles and len(set(args.profiles)) != len(args.profiles):
        parser.error("Duplicate profiles")
    if args.context is None:
        args.context = 16384 if args.gpu == "L4" else 65536
    if args.hold_on_error and args.lora:
        parser.error("--hold-on-error は公開ベースモデルの速度測定専用です")
    if args.both and args.lora:
        parser.error("LoRAの比較では --both を外して --base を選んでください")
    if not 0 < args.cu <= 100:
        parser.error("0 < CU <= 100")
    ROOT.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="speed-", dir=ROOT))
    print(folder, flush=True)
    opts = ["--context", str(args.context), "--k", *map(str, args.k)]
    if args.profiles:
        opts += ["--profiles", *args.profiles, "--repeats", "4"]
    if args.both:
        opts += ["--models", "interleaved-sft", "thinking"]
    else:
        opts += ["--models", args.base]
    files = bundle()
    adapter_files, ranks = payload(args.lora, BASES[args.base][0])
    files.update(adapter_files)
    if ranks:
        opts += ["--adapters", json.dumps(ranks)]
    expected = (1 + len(args.k)) * (1 + int(args.both) + len(ranks))
    expected *= len(args.profiles or [None])
    with tempfile.TemporaryDirectory() as tmp:
        key = Path(tmp) / "key"
        archive = Path(tmp) / "input.tar"
        pack(folder, archive, files, args.gpu, opts)
        log = folder / "speed.log"
        with session(folder, args.gpu, args.cu, args.high_mem) as (name, guard):
            cmd = launch(name, key, opts, speed=True, hold=args.hold_on_error)
            if args.hold_on_error:
                rows = held_run(folder, archive, files, args.gpu, opts, cmd, guard, expected)
            else:
                with (
                    archive.open("rb") as data,
                    log.open("w") as out,
                    process(cmd, stdin=data, stdout=out, stderr=out) as ssh,
                ):
                    while ssh.poll() is None:
                        if guard.poll() is not None:
                            raise RuntimeError("CU監視またはセッションが終了しました")
                        time.sleep(3)
                rows = results(log)
                if ssh.returncode or len(rows) != expected:
                    save(folder / "speed.partial.json", rows)
                    raise RuntimeError(f"Incomplete Colab speed data: {log}")
                save(folder / "speed.json", rows)
        for row in rows:
            print(row["model"][0], row["adapter"], row.get("profile"), row["k"], "一致", row.get("all_match"))
            for batch in row["batches"]:
                print({k: v for k, v in batch.items() if k != "samples"})


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
