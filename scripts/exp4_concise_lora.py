#!/usr/bin/env python3
"""Exp 4: Concise-Thinking & Vocab-Recovery QLoRA dataset generator + trainer on M3 Pro (36GB).

Strictly zero overlap with `eval_suite.py` (12 test tasks) to ensure completely fair evaluation!
Trains a lightweight LoRA adapter that keeps Harmony thinking ultra-concise (telegraphic formulas/bullets)
while preserving full mathematical, Japanese, and coding accuracy.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 24 diverse training examples (Math, STEM, Logic, Japanese, Code, JSON) — ZERO overlap with eval_suite.py!
CONCISE_TRAIN_DATA = [
    ("19 × 24 を計算して。", "19×20=380, 19×4=76, 合計456。", "19 × 24 = **456** です。"),
    ("36 × 45 は？", "36×45 = 18×90 = 1620。", "36 × 45 = **1620** です。"),
    ("2の8乗 + 3の4乗 を求めて。", "2^8=256, 3^4=81, 256+81=337。", "256 + 81 = **337** です。"),
    ("二次方程式 x^2 - 9x + 20 = 0 の解を求めて。", "(x-4)(x-5)=0 → x=4, 5。", "\\(x = 4\\) または \\(x = 5\\) です。"),
    ("二次方程式 x^2 + 2x - 15 = 0 の解は？", "(x+5)(x-3)=0 → x=-5, 3。", "\\(x = -5\\) または \\(x = 3\\) です。"),
    ("連立方程式 3x + y = 14, x - y = 2 を解いて。", "足すと4x=16→x=4, y=2。", "\\(x = 4, y = 2\\) です。"),
    ("連立方程式 x + 2y = 10, x - y = 1 を解いて。", "引くと3y=9→y=3, x=4。", "\\(x = 4, y = 3\\) です。"),
    ("コインを3回投げたとき、すべて表が出る確率は？", "(1/2)^3 = 1/8。", "確率は **1/8** です。"),
    ("赤玉3個・白玉2個から1個引くとき赤玉の確率を分数で。", "3/(3+2)=3/5。", "**3/5** です。"),
    ("抵抗 10 Ω に電流 2 A が流れるときの電圧(V)と電力(W)は？", "V=IR=20V, P=VI=40W。", "電圧は **20 V**、消費電力は **40 W** です。"),
    ("時速 60 km で 2.5 時間走ると何 km 進みますか？", "60×2.5=150km。", "**150 km** です。"),
    ("底辺 8 cm、高さ 5 cm の三角形の面積は？", "8×5/2=20。", "**20 cm²** です。"),
    ("Pythonでリストの合計と平均をタプルで返す関数 sum_and_avg(nums) を簡潔に。", "空なら(0,0.0)、それ以外はsumとsum/len。", "```python\ndef sum_and_avg(nums: list[float]) -> tuple[float, float]:\n    if not nums:\n        return (0.0, 0.0)\n    total = sum(nums)\n    return (total, total / len(nums))\n```"),
    ("Pythonで2つの整数の最大公約数を求める関数 my_gcd(a, b) をコードブロックのみで。", "ユークリッド互除法 while b: a, b = b, a%b。", "```python\ndef my_gcd(a: int, b: int) -> int:\n    while b:\n        a, b = b, a % b\n    return abs(a)\n```"),
    ("Pythonで整数リストから重複を除き昇順ソートして返す関数 unique_sorted(arr) を簡潔に。", "sorted(set(arr))で1行。", "```python\ndef unique_sorted(arr: list[int]) -> list[int]:\n    return sorted(set(arr))\n```"),
    ("Pythonで文字列中の母音(a,e,i,o,u)の個数を数える関数 count_vowels(s) をコードブロックのみで。", "lower()してaeiouに含まれる文字数をsum。", "```python\ndef count_vowels(s: str) -> int:\n    return sum(1 for ch in s.lower() if ch in \"aeiou\")\n```"),
    ("Swiftで配列をチャンク分割する簡単な関数を書いて。", "strideでスライス生成。", "```swift\nfunc chunked<T>(_ array: [T], size: Int) -> [[T]] {\n    stride(from: 0, to: array.count, by: size).map {\n        Array(array[$0..<min($0 + size, array.count)])\n    }\n}\n```"),
    ("HTTPのステータスコード 404 と 500 の違いを2行で。", "404=リソース不在(クライアント側), 500=サーバー内部エラー。", "- **404 Not Found**: 指定されたURLのリソースが見つからない（クライアント側の指定ミス等）。\n- **500 Internal Server Error**: サーバー内部の処理で予期しないエラーが発生した。"),
    ("TCPとUDPの違いを簡潔に3点で。", "接続型/信頼性/速度の3点。", "- **接続方式**: TCPは接続確立が必要、UDPはコネクションレス。\n- **信頼性**: TCPは再送・順序保証あり、UDPは保証なし。\n- **用途**: TCPはWeb・メール、UDPは動画配信・ゲームなど低遅延重視。"),
    ("「会議の時間を変更したいです」を丁寧なビジネス敬語1文で。", "", "恐れ入りますが、会議の日時をご変更いただけますでしょうか。"),
    ("「確認してください」を上司向けの丁寧な敬語1文で。", "", "お手数をおかけいたしますが、ご確認のほどよろしくお願い申し上げます。"),
    ('リンゴとミカンについて {"fruits": [{"name": "...", "color": "..."}]} 形式のJSONのみで出力して。', "", '{"fruits": [{"name": "リンゴ", "color": "赤"}, {"name": "ミカン", "color": "オレンジ"}]}'),
    ("日本の三大都市圏を各行「- 」で始まるちょうど3行の箇条書きで。", "", "- 東京圏（首都圏）：政治・経済の中心地。\n- 大阪圏（近畿圏）：商業と歴史文化の中心地。\n- 名古屋圏（中京圏）：自動車など製造業の集積地。"),
    ("機械学習の過学習を防ぐ代表的な方法をちょうど3行の箇条書き（各行「- 」始まり）で。", "", "- 正則化（L1/L2）や Dropout でモデルの複雑さを抑える。\n- データ拡張や学習データの増加で汎化性能を高める。\n- 交差検証と Early Stopping で最適な学習ステップで停止する。"),
]

VALID_DATA = [
    ("14 × 15 は？", "14×10=140, 14×5=70, 計210。", "14 × 15 = **210** です。"),
    ("x^2 - 5x + 4 = 0 の解は？", "(x-1)(x-4)=0 → x=1, 4。", "\\(x = 1\\) または \\(x = 4\\) です。"),
]


def render_row(user_text: str, thinking: str, answer: str) -> str:
    sys_hdr = (
        "<|start|>system<|message|>You are LLM-jp-4, a large language model trained by LLM-jp.\n"
        "Knowledge cutoff: 2025-12\nCurrent date: 2026-12-15\n\nReasoning: low\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
    )
    user_blk = f"<|start|>user<|message|>{user_text}<|end|>"
    think_blk = f"<|start|>assistant<|channel|>analysis<|message|>{thinking}<|end|>"
    ans_blk = f"<|start|>assistant<|channel|>final<|message|>{answer}<|return|>"
    return sys_hdr + user_blk + think_blk + ans_blk


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Concise-Thinking LoRA via mlx_lm")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "experiments" / "concise_lora_data")
    ap.add_argument("--adapter-out", type=Path, default=ROOT / "experiments" / "concise_lora_adapter")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--num-layers", type=int, default=8)
    args = ap.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    train_lines = [json.dumps({"text": render_row(u, t, a)}, ensure_ascii=False) for u, t, a in CONCISE_TRAIN_DATA]
    valid_lines = [json.dumps({"text": render_row(u, t, a)}, ensure_ascii=False) for u, t, a in VALID_DATA]
    (args.data_dir / "train.jsonl").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (args.data_dir / "valid.jsonl").write_text("\n".join(valid_lines) + "\n", encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        str(args.model),
        "--train",
        "--data",
        str(args.data_dir),
        "--adapter-path",
        str(args.adapter_out),
        "--iters",
        str(args.iters),
        "--batch-size",
        "1",
        "--learning-rate",
        str(args.lr),
        "--num-layers",
        str(args.num_layers),
        "--steps-per-report",
        "10",
        "--steps-per-eval",
        "30",
        "--grad-checkpoint",
        "--trust-remote-code",
    ]
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
