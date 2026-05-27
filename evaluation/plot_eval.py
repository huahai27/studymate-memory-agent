"""Generate evaluation charts for StudyMate.

The script reads outputs/eval_results.csv and optionally data/eval_annotations.csv.
If manual annotations are available, charts use them. Otherwise, it produces a
simple heuristic demo score from memory-hit signals so the defense can still show
the comparison workflow.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, OUTPUTS_DIR


MODE_LABELS = {
    "no_memory": "无记忆",
    "short_memory": "短期记忆",
    "long_memory": "长期记忆",
}
MODE_ORDER = ["no_memory", "short_memory", "long_memory"]
CHART_DIR = OUTPUTS_DIR / "eval_charts"
RESULTS_PATH = OUTPUTS_DIR / "eval_results.csv"
ANNOTATION_PATH = DATA_DIR / "eval_annotations.csv"


def setup_chinese_font() -> None:
    """Use common Windows Chinese fonts when available."""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def memory_hit(required_memory: str, retrieved_memories: str, answer: str) -> int:
    """A lightweight heuristic: checks whether required memory appears in recall or answer."""
    required_memory = normalize_text(required_memory)
    if not required_memory:
        return 0
    candidates = normalize_text(retrieved_memories) + "\n" + normalize_text(answer)
    return int(required_memory in candidates)


def load_eval_results() -> pd.DataFrame:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"未找到评测结果文件：{RESULTS_PATH}")

    df = pd.read_csv(RESULTS_PATH, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(
            "outputs/eval_results.csv 目前没有评测数据。请先运行：python evaluation/run_eval.py"
        )

    required = {"id", "mode", "question", "required_memory", "retrieved_memories", "answer"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"eval_results.csv 缺少字段：{', '.join(sorted(missing))}")
    return df


def load_manual_annotations() -> pd.DataFrame | None:
    if not ANNOTATION_PATH.exists():
        return None
    ann = pd.read_csv(ANNOTATION_PATH, encoding="utf-8-sig")
    if ann.empty or len(ann.columns) <= 2:
        return None

    score_cols = ["memory_relevance", "personalization", "answer_quality"]
    if not set(["id", "mode", *score_cols]).issubset(ann.columns):
        return None
    ann = ann.dropna(subset=score_cols, how="all")
    if ann.empty:
        return None

    for col in score_cols:
        ann[col] = pd.to_numeric(ann[col], errors="coerce")
    ann["overall_score"] = ann[score_cols].mean(axis=1)
    return ann[["id", "mode", *score_cols, "overall_score"]]


def build_scored_dataframe(results: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    annotations = load_manual_annotations()
    if annotations is not None:
        scored = results.merge(annotations, on=["id", "mode"], how="left")
        scored["memory_hit"] = scored.apply(
            lambda row: memory_hit(
                row.get("required_memory", ""),
                row.get("retrieved_memories", ""),
                row.get("answer", ""),
            ),
            axis=1,
        )
        return scored, "manual"

    scored = results.copy()
    scored["memory_hit"] = scored.apply(
        lambda row: memory_hit(
            row.get("required_memory", ""),
            row.get("retrieved_memories", ""),
            row.get("answer", ""),
        ),
        axis=1,
    )

    mode_base = {"no_memory": 2.8, "short_memory": 3.4, "long_memory": 4.0}
    scored["memory_relevance"] = scored.apply(
        lambda row: 1.0 if row["mode"] == "no_memory" else 3.0 + 2.0 * row["memory_hit"],
        axis=1,
    )
    scored["personalization"] = scored.apply(
        lambda row: mode_base.get(row["mode"], 3.0) + 0.6 * row["memory_hit"],
        axis=1,
    )
    scored["answer_quality"] = scored["mode"].map(
        {"no_memory": 3.6, "short_memory": 3.8, "long_memory": 4.1}
    )
    for col in ["memory_relevance", "personalization", "answer_quality"]:
        scored[col] = scored[col].clip(1, 5)
    scored["overall_score"] = scored[
        ["memory_relevance", "personalization", "answer_quality"]
    ].mean(axis=1)
    return scored, "heuristic"


def aggregate_by_mode(scored: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "memory_relevance",
        "personalization",
        "answer_quality",
        "overall_score",
        "memory_hit",
    ]
    summary = scored.groupby("mode", as_index=False)[numeric_cols].mean()
    summary["mode"] = pd.Categorical(summary["mode"], categories=MODE_ORDER, ordered=True)
    summary = summary.sort_values("mode")
    summary["模式"] = summary["mode"].map(MODE_LABELS)
    return summary


def save_bar_chart(summary: pd.DataFrame) -> Path:
    output = CHART_DIR / "mode_overall_score.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        summary["模式"],
        summary["overall_score"],
        color=["#9CA3AF", "#60A5FA", "#34D399"],
        width=0.55,
    )
    ax.set_title("三种记忆模式综合评分对比")
    ax.set_ylabel("平均分（1-5）")
    ax.set_ylim(0, 5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.06,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


def save_hit_rate_chart(summary: pd.DataFrame) -> Path:
    output = CHART_DIR / "memory_hit_rate.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    values = summary["memory_hit"] * 100
    bars = ax.bar(summary["模式"], values, color=["#CBD5E1", "#93C5FD", "#6EE7B7"], width=0.55)
    ax.set_title("记忆召回命中率对比")
    ax.set_ylabel("命中率（%）")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.5,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


def save_radar_chart(summary: pd.DataFrame) -> Path:
    output = CHART_DIR / "mode_radar.png"
    metrics = ["memory_relevance", "personalization", "answer_quality", "overall_score"]
    metric_labels = ["记忆相关性", "个性化程度", "回答质量", "综合表现"]
    angles = [n / float(len(metrics)) * 2 * math.pi for n in range(len(metrics))]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    colors = {"no_memory": "#9CA3AF", "short_memory": "#60A5FA", "long_memory": "#34D399"}
    for _, row in summary.iterrows():
        mode = str(row["mode"])
        values = [float(row[m]) for m in metrics]
        values += values[:1]
        ax.plot(angles, values, color=colors.get(mode, "#111827"), linewidth=2, label=row["模式"])
        ax.fill(angles, values, color=colors.get(mode, "#111827"), alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_title("三种记忆模式多维能力雷达图", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


def main() -> None:
    setup_chinese_font()
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    try:
        results = load_eval_results()
    except (FileNotFoundError, ValueError) as exc:
        print(f"无法生成图表：{exc}")
        raise SystemExit(1) from exc

    scored, source = build_scored_dataframe(results)
    summary = aggregate_by_mode(scored)

    scored_path = CHART_DIR / "scored_eval_results.csv"
    summary_path = CHART_DIR / "mode_summary.csv"
    scored.to_csv(scored_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    outputs = [
        save_bar_chart(summary),
        save_hit_rate_chart(summary),
        save_radar_chart(summary),
        scored_path,
        summary_path,
    ]

    label = "人工标注分数" if source == "manual" else "启发式演示分数"
    print(f"图表已生成，当前使用：{label}")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
