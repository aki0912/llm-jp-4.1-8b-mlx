from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parents[1] / "ft27"))
import paired
import pytest
import run

sys.path.pop(0)


@pytest.mark.parametrize("profile", [None, "t07-p90"])
def test_two_servers_one_connection(tmp_path, monkeypatch, profile):
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "speed.py"
    src.write_text("""
from contextlib import contextmanager
from pathlib import Path
@contextmanager
def engine(base,k,context,ranks,parallel,profile=None):
    assert (base,context,ranks,parallel) == ('thinking',16384,{},2)
    with Path('order').open('a') as out:
        print(k,profile,file=out)
    yield
""")
    monkeypatch.setattr(paired, "bundle", lambda: {"speed.py": src})
    monkeypatch.setattr(
        paired,
        "WORKER",
        paired.WORKER.replace(
            "print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader'], text=True).strip())",
            "",
        ),
    )
    calls = []
    monkeypatch.setattr(paired, "score", lambda directory, *_: calls.append(directory.name))
    deadline = time.monotonic() + 10

    def tick(seconds):
        assert time.monotonic() < deadline
        threading.Event().wait(0.02)

    monkeypatch.setattr(paired.time, "sleep", tick)
    with (
        open("log", "wb") as out,
        open("log", "rb") as reader,
        run.process(
            ["bash", "-c", paired.remote_cmd(profile)], stdin=subprocess.PIPE, stdout=out, stderr=out
        ) as child,
    ):
        for mode, k in paired.MODES.items():
            d = tmp_path / mode
            d.mkdir()
            paired.stage(
                d, k, tmp_path / "bundle.tar", child, SimpleNamespace(poll=lambda: None), reader, profile
            )
        child.stdin.close()
        assert child.wait(timeout=3) == 0
    assert calls == ["off", "eagle3"]
    assert Path("ft27/order").read_text().splitlines() == [f"0 {profile}", f"3 {profile}"]
