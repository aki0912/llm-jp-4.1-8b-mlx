"""Build the single-file Colab speed notebook from the same versioned scripts."""

import json
from pathlib import Path

from compare import bundle
from run import digest


def build():
    cells = []

    def cell(kind, content):
        values = dict(cell_type=kind, metadata={}, source=content.splitlines(keepends=True))
        if kind == "code":
            values.update(execution_count=None, outputs=[])
        cells.append(values)

    cell(
        "markdown",
        """# LLM-jp 4.1 8B の生成速度を比較する
GPUランタイムで上から実行します。A100またはH100を推奨します。contextが0ならL4で16,384、それ以外で65,536に設定します。
公開モデルをダウンロードし、固定した版のトークナイザーコードを実行します。Driveへの接続は不要です。

本体はBF16、全語彙のままです。通常推論と先読みで同じ入力を使い、生成IDの一致と速度を調べます。
このノートは開発用の速度測定専用です。Harborの採点やモデルが生成したコマンドの実行はしません。

**ノートブックにはCUの自動停止機能がありません。** 終了したら結果をダウンロードし、ランタイムを切断・削除してください。""",
    )
    cell(
        "code",
        """import subprocess, tempfile, json, sys
from pathlib import Path
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
work = Path(tempfile.mkdtemp(prefix="ft27-"))
# 普段の測定と同じ文脈長を指定
context = 0 # @param [0, 16384, 32768, 65536] {type:"raw"}
if context == 0:
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
    context = 16384 if "L4" in gpu else 65536
print("context", context)
k = 3 # @param [1, 2, 3, 4, 5, 6] {type:"raw"}
profiles = "" # @param ["", "t0 t02 t06 t07 t1", "t07 t07-p90 t07-k20 t07-r105", "t0 t02 t06 t07 t1 t07-p90 t07-k20 t07-r105"]
both = True # @param {type:"boolean"}""",
    )
    files = bundle()
    sources = {name: path.read_text() for name, path in files.items()}
    hashes = "".join(f"{digest(path)}  {name}\n" for name, path in files.items())
    cell("markdown", "## 推論に使うファイルを準備する")
    cell(
        "code",
        "sources = "
        + repr(sources)
        + "\nfor name, source in sources.items():\n    (work / name).write_text(source)\n"
        + "(work / 'checksums').write_text("
        + repr(hashes)
        + ")\nprint('準備完了')",
    )
    cells[-1]["metadata"] = {"cellView": "form"}
    cells[-1]["source"].insert(0, "# @title 測定用スクリプトとパッケージのバージョンを展開\n")
    cell(
        "markdown",
        """## 通常推論と先読みを同じGPUで測る
最初の起動では依存ライブラリの導入とCUDA Graphの準備に時間がかかります。各条件でウォームアップ後、256トークンずつ生成します。
`profiles` が空なら従来通り温度0で1並列・4並列を各3回測ります。設定を選ぶと2並列を各4回測ります。
t0、t02、t06、t07、t1 は温度0、0.2、0.6、0.7、1.0です。t07の派生はそれぞれ top_p=0.9、top_k=20、repetition_penalty=1.05 を単独で変更します。
`both` が有効なら、thinkingでEAGLE-3、interleaved-sftでGPU n-gramを比較します。無効の場合はthinkingだけを測ります。""",
    )
    cell(
        "code",
        """cmd = [sys.executable, "-u", "speed.py", "--context", str(context), "--k", str(k)]
if profiles:
    cmd += ["--profiles", *profiles.split(), "--repeats", "4"]
if both:
    cmd += ["--models", "interleaved-sft", "thinking"]
rows = []
with subprocess.Popen(cmd, cwd=work, stdout=subprocess.PIPE, text=True) as proc:
    for line in proc.stdout:
        if line.startswith("FT27_RESULT "):
            rows.append(json.loads(line.split(" ", 1)[1]))
            (work / "speed.json").write_text(json.dumps(rows, indent=2))
        else:
            print(line, end="")
    if proc.wait():
        raise RuntimeError("実行ログとGPUメモリを確認してください")""",
    )
    cell(
        "markdown",
        """## 測定結果
「生成」は初回の出力後の1リクエストあたりの中央値、「合計」は入力処理を含む全リクエストの処理量です。単位はどちらもtoken/sです。
一致は通常推論との比較です。全件一致しても他の入力や確率的な生成で同じ結果になる保証はありません。""",
    )
    cell(
        "code",
        """import pandas as pd
display(pd.DataFrame([dict(モデル=r["model"][0].split("/")[-1], 設定=r.get("profile") or "t0", 先読み=r["method"], 並列=b["concurrency"],
    生成=b["decode_tps"], 合計=b["total_tps"], 生成倍率=b.get("decode_ratio"), 初回ms=b["ttft_ms"],
    生成ID一致=f'{b["identical"]}/{b["compared"]}' if "identical" in b else "—",
    採択率=(b.get("draft_stats") or {}).get("acceptance"), 平均受理長=(b.get("draft_stats") or {}).get("mean_acceptance_length"),
    bash有効=r["tool"]["valid_bash"], ツール出力一致=r.get("tool_match"))
    for r in rows for b in r["batches"]]).round(2))""",
    )
    cell(
        "code",
        """from google.colab import files
files.download(str(work / "speed.json"))""",
    )
    return dict(
        cells=cells,
        metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"), accelerator="GPU"),
        nbformat=4,
        nbformat_minor=4,
    )


if __name__ == "__main__":
    Path(__file__).with_name("speed.ipynb").write_text(
        json.dumps(build(), ensure_ascii=False, indent=1) + "\n"
    )
