"""One paid Colab runtime per experiment. Stop only the runtime created here."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid


def cli():
    python = os.environ.get("FT27_COLAB_PYTHON")
    return [python, str(Path(__file__).with_name("ipv4.py"))] if python else ["colab"]


def usage():
    text = subprocess.check_output([*cli(), "usage"], text=True, timeout=20)
    return tuple(
        float(re.search(label + r":\s*([\d.]+)", text)[1])
        for label in ("Current balance", "Usage rate", "Active assignments")
    )


def stop(name):
    for delay in (0, 3, 10):
        time.sleep(delay)
        try:
            subprocess.run([*cli(), "stop", "-s", name], timeout=35, check=True)
            return
        except subprocess.SubprocessError:
            try:
                if usage()[2] == 0:
                    return
            except (subprocess.SubprocessError, TypeError, ValueError, OSError):
                pass
    raise RuntimeError(f"停止を確認できません。colab sessions で {name} を確認してください")


def limit_reached(budget, elapsed, rate, spent):
    # Leave time for polling and VM release. Billing may be delayed.
    return max(spent, elapsed * rate / 3600) + rate * 120 / 3600 >= budget


def watch(name, marker, parent, start, before, budget):
    failures = 0
    rate = 0
    while not marker.exists():
        try:
            os.kill(parent, 0)
        except ProcessLookupError:
            break
        try:
            balance, current, assignments = usage()
            elapsed = time.time() - start
            print(json.dumps(dict(elapsed=round(elapsed), balance=balance, rate=current)), flush=True)
            rate = max(rate, current)
            if assignments > 1 or (elapsed > 120 and current <= 0):
                break
            if limit_reached(budget, elapsed, rate, before - balance):
                break
            failures = 0
        except (subprocess.SubprocessError, TypeError, ValueError, OSError):
            failures += 1
            if failures >= 3:
                break
        time.sleep(15)
    if not marker.exists():
        stop(name)
        marker.touch()


@contextmanager
def session(directory, gpu, budget, high_mem=False):
    name = "ft27-" + uuid.uuid4().hex[:12]
    before, rate, active = usage()
    if active or rate or before <= budget:
        raise RuntimeError("他のセッションの稼働状況または残高を確認してください")
    marker = directory / (name + ".stopped")
    start = time.time()
    print("Colab", name, gpu, before, "CU", flush=True)
    with (directory / (name + ".jsonl")).open("x") as log:
        guard = subprocess.Popen(
            [
                sys.executable,
                __file__,
                name,
                str(marker),
                str(os.getpid()),
                str(start),
                str(before),
                str(budget),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        cmd = [*cli(), "new", "-s", name, "--gpu", gpu]
        if high_mem:
            cmd.append("--high-mem")
        env = os.environ.copy()
        env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "1")
        subprocess.run(cmd, check=True, timeout=115, env=env)
        if guard.poll() is not None or marker.exists():
            raise RuntimeError("CU 監視が停止しました")
        yield name, guard
    finally:
        if not marker.exists():
            stop(name)
            marker.touch()
        if guard.poll() is None:
            guard.terminate()
            guard.wait(timeout=25)
        print("Colab usage", usage(), flush=True)


if __name__ == "__main__":
    _, session_name, path, pid, started, balance, cu = sys.argv
    if not re.fullmatch("ft27-[0-9a-f]{12}", session_name):
        raise ValueError(session_name)
    watch(session_name, Path(path), int(pid), float(started), float(balance), float(cu))
