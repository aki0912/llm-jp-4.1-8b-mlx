"""Exercise the real local Harbor path with two fixed non-solving responses, zero CU."""

import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import relay
import run


def fixed_response(port, body):
    request = json.loads(body)
    assert "bash" in [tool["function"]["name"] for tool in request["tools"]]
    call = dict(
        id="call_test",
        type="function",
        function=dict(
            name="bash", arguments=json.dumps(dict(command="echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))
        ),
    )
    message = dict(role="assistant", content="", tool_calls=[call])
    return 200, json.dumps(
        dict(
            id="chatcmpl-test",
            created=int(time.time()),
            object="chat.completion",
            model=request["model"],
            usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            choices=[dict(index=0, finish_reason="tool_calls", message=message)],
        )
    ).encode()


def main():
    relay.post = fixed_response
    models = ["mock1", "mock2"]
    names = ["log-summary-date-ranges"]
    folder = Path(tempfile.mkdtemp(prefix="smoke-", dir=run.ROOT))
    print(folder, flush=True)
    run.prepare_tasks(run.ROOT / "ja", names, folder / "tasks")
    with relay.bridge(0, None, models, folder / "requests.jsonl") as server:
        run.LOCAL = server.server_port
        threading.Thread(target=server.serve_forever, daemon=True).start()
        run.save(folder / "job.json", run.harbor_config(folder, models, names, 1, 2))
        with (folder / "harbor.log").open("w") as out:
            subprocess.run(
                [run.ROOT / "venv/bin/harbor", "run", "-c", folder / "job.json"],
                check=True,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=dict(
                    os.environ,
                    VLLM_API_KEY="dummy",
                    HARBOR_DISABLE_TELEMETRY="1",
                    LITELLM_LOCAL_MODEL_COST_MAP="True",
                ),
            )
        server.shutdown()
    report = run.summarize(folder / "harbor")
    report["measurement"] = "mock"
    run.save(folder / "summary.json", report)
    for model in models:
        summary = report["candidates"]["openai/" + model]
        print(model, summary)
        if (
            summary["tool_calls"] != 1
            or summary["scored"] != 1
            or summary["checks_total"] != 2
            or summary["passed"]
        ):
            raise RuntimeError("Unexpected smoke result")


if __name__ == "__main__":
    main()
