"""Show fixed-length measurements and task scores in separate tables."""

import argparse
import json
from pathlib import Path


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def speed_rows(records):
    for row in records:
        for b in row["batches"]:
            draft = b.get("draft_stats") or {}
            yield (
                row["model"][0].split("/")[-1],
                row["adapter"],
                row.get("profile") or "t0",
                row["method"],
                b["concurrency"],
                fmt(b["decode_tps"]),
                fmt(b["total_tps"]),
                fmt(b.get("total_ratio")),
                fmt(draft.get("acceptance")),
                fmt(draft.get("mean_acceptance_length")),
                "○" if row["tool"]["valid_bash"] else "×",
            )


def task_rows(pair):
    for mode in ("off", "eagle3"):
        result = pair[mode]
        score, req = result["score"], result["requests"]
        # The archived L4 report keeps trial details outside the score object.
        trials = score.get("trials", result.get("trials", []))
        exits = [t.get("agent_exit") for t in trials]
        scored = score["scored"]
        complete = scored and scored == score.get("expected", len(trials))
        yield (
            result.get("profile") or "モデル既定",
            mode,
            f"{score['passed']}/{scored}" if complete else "欠測",
            f"{score['checks_passed']}/{score['checks_total']}",
            fmt(result["job_wall_seconds"]),
            fmt(req["tokens_per_request_second"]),
            req["output_tokens"],
            score["tool_calls"],
            exits.count("RepeatedFormatError") if exits and all(exits) else "—",
            req["length_stops"],
            fmt((result.get("draft_stats") or {}).get("acceptance")),
        )


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    speeds, tasks = [], []
    for path in args.files:
        data = json.loads(path.read_text())
        if isinstance(data, list):
            speeds.extend(speed_rows(data))
        else:
            tasks.extend(task_rows(data))
    if speeds:
        table(
            "モデル LoRA 設定 先読み 並列 生成t/s 合計t/s 合計倍率 採択率 平均受理長 bash形式".split(), speeds
        )
    if tasks:
        print()
        table("設定 先読み 合格 検査 秒 応答t/s 出力 ツール 形式エラー終了 長さ終了 採択率".split(), tasks)


if __name__ == "__main__":
    main()
