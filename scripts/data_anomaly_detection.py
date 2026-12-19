# -*- coding: utf-8 -*-
"""
模块 7：异常检测（Anomaly Detection）
=====================================

对应大作业 README 规划的「异常检测」模块，基于预处理阶段产出的
``output/tables/图像级特征表_标准化.csv``（或回退到未标准化特征表），在
**train 训练集上拟合阈值 / 模型结构**，再对 valid、test 集合检测异常，
避免信息泄漏。

实现的三类无监督异常检测方法：
  1. IQR 单维阈值法（四分位距）
  2. Isolation Forest（孤立森林）
  3. DBSCAN 密度聚类离群点（噪声点）

三类方法结果通过多数投票得到综合异常标记，结果按仓库既有约定分别落盘到：
  - output/tables  结果表 / 阈值表 / 方法汇总表（CSV）
  - output/figures 异常率对比图、评分分布图、PCA 投影图、特征对比图（PNG）
  - output/summary JSON 与 Markdown 摘要

运行方式：在仓库根目录执行  ``python scripts/data_anomaly_detection.py``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 路径常量（与仓库其它脚本保持一致：output 按 figures / tables / summary 分层）
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
OUT_DIR = BASE_DIR / "output"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
SUM_DIR = OUT_DIR / "summary"

SPLITS = ["train", "valid", "test"]

# 图像级数值统计特征（标准化表中已做 z-score；回退原始表时脚本内部再标准化）
NUM_COLS: List[str] = [
    "num_objects", "n_classes",
    "area_mean", "area_max", "area_std",
    "cx_mean", "cy_mean", "cx_std", "cy_std",
]

# 模型超参数
RANDOM_STATE = 42
IF_CONTAMINATION = 0.05      # 孤立森林预设的异常样本比例
DBSCAN_EPS = 1.2             # DBSCAN 邻域半径（标准化特征空间）
DBSCAN_MIN_SAMPLES = 5       # DBSCAN 最小邻域样本数
IQR_K = 1.5                  # 四分位距倍数
IQR_OUTLIER_DIM_THRESHOLD = 2  # 命中越界维度数达到该值即判为 IQR 异常（≥2 维同时偏离，抑制单维噪声）
VOTE_THRESHOLD = 2           # 综合投票：>=2 种方法判异常即综合异常

# 中文字体（避免 matplotlib 负号 / 中文乱码）；先设样式再覆写字体，避免被 seaborn 重置
sns.set_style("whitegrid")
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans SC", "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 数据读取
# ---------------------------------------------------------------------------
def _find_feature_table() -> Path:
    """优先读取标准化特征表，缺失时回退到未标准化特征表。"""
    standard = TAB_DIR / "图像级特征表_标准化.csv"
    raw = TAB_DIR / "图像级特征表.csv"
    if standard.exists():
        return standard
    if raw.exists():
        return raw
    raise FileNotFoundError(f"未在 {TAB_DIR} 下找到图像级特征表（标准化或原始）")


def load_feature_table() -> pd.DataFrame:
    """读取图像级特征表，必要时对数值列做 z-score 标准化（仅用 train 拟合）。"""
    path = _find_feature_table()
    df = pd.read_csv(path)
    df = df[df["split"].isin(SPLITS)].reset_index(drop=True)

    # 标准化表的数值列已是 z-score；原始表则内部标准化，防止量纲主导距离类方法。
    if "标准化" not in path.name:
        train_mask = df["split"] == "train"
        scaler = StandardScaler()
        df.loc[train_mask, NUM_COLS] = scaler.fit_transform(
            df.loc[train_mask, NUM_COLS]
        )
        df.loc[~train_mask, NUM_COLS] = scaler.transform(
            df.loc[~train_mask, NUM_COLS]
        )

    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[NUM_COLS] = df[NUM_COLS].fillna(df[NUM_COLS].median())
    return df


def load_label_issue_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    关联清洗后标注框信息表，统计每张图的问题框数量（越界 / 极小框 / 极端长宽比），
    作为异常画像的佐证特征；标注表缺失时置 0，不阻断主流程。
    """
    issue_path = TAB_DIR / "清洗后图像标注框信息表.csv"
    issue_cols = ["n_clipped", "n_tiny_area", "n_extreme_aspect", "n_issue_boxes"]
    if not issue_path.exists():
        for c in issue_cols:
            df[c] = 0
        return df

    lab = pd.read_csv(issue_path)
    agg = (
        lab.groupby("image")
        .agg(
            n_clipped=("clipped", "sum"),
            n_tiny_area=("tiny_area", "sum"),
            n_extreme_aspect=("extreme_aspect", "sum"),
        )
        .reset_index()
    )
    agg["n_issue_boxes"] = agg[
        ["n_clipped", "n_tiny_area", "n_extreme_aspect"]
    ].sum(axis=1)

    out = df.merge(agg, on="image", how="left")
    for c in issue_cols:
        out[c] = out[c].fillna(0).astype(int)
    return out


def feature_columns(df: pd.DataFrame) -> List[str]:
    """返回参与模型的特征列：数值统计列 + 类别存在性哑变量。"""
    presence = [c for c in df.columns if c.startswith("has_")]
    return NUM_COLS + presence


# ---------------------------------------------------------------------------
# 方法一：IQR 单维阈值法
# ---------------------------------------------------------------------------
def compute_iqr_thresholds(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    在 train 集上为每个数值特征计算四分位阈值。

    当某列四分位间距 IQR≈0（取值高度集中 / 离散扎堆）时，1.5×IQR 区间会
    塌缩成单点，此时回退到「中位数 ± 3×标准差」的稳健区间，避免阈值失效。
    """
    rows: List[Dict] = []
    for col in NUM_COLS:
        s = train_df[col]
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        median = s.median()
        std = s.std()
        if iqr > 1e-6:
            lower = q1 - IQR_K * iqr
            upper = q3 + IQR_K * iqr
            basis = "IQR"
        else:
            lower = median - 3 * std
            upper = median + 3 * std
            basis = "std3"
        rows.append(
            {
                "feature": col,
                "Q1": round(q1, 6),
                "Q3": round(q3, 6),
                "IQR": round(iqr, 6),
                "std": round(std, 6),
                "basis": basis,
                "lower_bound": round(lower, 6),
                "upper_bound": round(upper, 6),
            }
        )
    return pd.DataFrame(rows)


def iqr_detect(df: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    """统计每行越界维度数，并给出 IQR 异常二值标记。"""
    bounds = thresholds.set_index("feature")
    outlier_dims = np.zeros(len(df), dtype=int)
    for col in NUM_COLS:
        lower = bounds.loc[col, "lower_bound"]
        upper = bounds.loc[col, "upper_bound"]
        outlier_dims += ((df[col] < lower) | (df[col] > upper)).astype(int).values
    df = df.copy()
    df["iqr_outlier_dims"] = outlier_dims
    df["iqr_anomaly"] = (
        df["iqr_outlier_dims"] >= IQR_OUTLIER_DIM_THRESHOLD
    ).astype(int)
    return df


# ---------------------------------------------------------------------------
# 方法二：Isolation Forest（孤立森林，仅在 train 拟合）
# ---------------------------------------------------------------------------
def fit_iforest(X_train: np.ndarray) -> IsolationForest:
    model = IsolationForest(
        n_estimators=200,
        contamination=IF_CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train)
    return model


# ---------------------------------------------------------------------------
# 方法三：DBSCAN 密度离群点（核心样本与邻域结构仅来自 train）
# ---------------------------------------------------------------------------
def dbscan_detect(X: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """
    在 train 上拟合 DBSCAN，记录核心样本；其余样本若到最近核心样本的距离
    大于 eps，则判为密度离群点（噪声）。返回 0/1 异常数组。
    """
    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES)
    db.fit(X_train)

    core_idx = db.core_sample_indices_
    if len(core_idx) == 0:
        # train 中没有形成核心样本时，按距离 train 中心的相对距离兜底判定
        center = X_train.mean(axis=0, keepdims=True)
        dist = np.linalg.norm(X - center, axis=1)
        return (dist > np.quantile(dist, 1 - IF_CONTAMINATION)).astype(int)

    core_vectors = X_train[core_idx]
    nn = NearestNeighbors(n_neighbors=1, n_jobs=-1)
    nn.fit(core_vectors)
    distances, _ = nn.kneighbors(X)
    distances = distances.ravel()
    return (distances > DBSCAN_EPS).astype(int)


# ---------------------------------------------------------------------------
# 汇总与落盘
# ---------------------------------------------------------------------------
def build_anomaly_table(
    df: pd.DataFrame,
    X: np.ndarray,
    train_mask: pd.Series,
) -> pd.DataFrame:
    train_df = df[train_mask]
    X_train = X[train_mask.values]

    # 1) IQR
    iqr_thresholds = compute_iqr_thresholds(train_df)
    df = iqr_detect(df, iqr_thresholds)

    # 2) Isolation Forest
    iforest = fit_iforest(X_train)
    df["iforest_score"] = iforest.decision_function(X)  # 越大越正常
    df["iforest_anomaly"] = (iforest.predict(X) == -1).astype(int)

    # 3) DBSCAN 离群点
    df["dbscan_anomaly"] = dbscan_detect(X, X_train)

    # 综合投票
    method_cols = ["iqr_anomaly", "iforest_anomaly", "dbscan_anomaly"]
    df["vote_count"] = df[method_cols].sum(axis=1)
    df["consensus_anomaly"] = (df["vote_count"] >= VOTE_THRESHOLD).astype(int)

    # 保存阈值表（供结果追溯）
    iqr_thresholds.to_csv(
        TAB_DIR / "IQR特征阈值表.csv", index=False, encoding="utf-8-sig"
    )
    return df


def summarize_methods(df: pd.DataFrame) -> pd.DataFrame:
    """按方法 × split 统计样本数、异常数与异常率。"""
    method_cols = [
        "iqr_anomaly", "iforest_anomaly", "dbscan_anomaly", "consensus_anomaly",
    ]
    rows: List[Dict] = []
    for split in SPLITS:
        sub = df[df["split"] == split]
        for method in method_cols:
            n = len(sub)
            n_anom = int(sub[method].sum())
            rows.append(
                {
                    "split": split,
                    "method": method.replace("_anomaly", ""),
                    "n_samples": n,
                    "n_anomaly": n_anom,
                    "anomaly_rate": round(n_anom / n, 4) if n else 0.0,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------
def plot_anomaly_rate(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_df = summary.copy()
    plot_df["anomaly_rate_pct"] = plot_df["anomaly_rate"] * 100
    sns.barplot(
        data=plot_df, x="method", y="anomaly_rate_pct",
        hue="split", palette="Set2", ax=ax,
    )
    ax.set_title("各异常检测方法在不同数据集上的异常率对比")
    ax.set_xlabel("检测方法")
    ax.set_ylabel("异常率（%）")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "各方法异常率分split对比.png", dpi=150)
    plt.close(fig)


def plot_iforest_score(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.histplot(
        data=df, x="iforest_score", hue="split",
        bins=40, kde=True, palette="Set2", ax=ax,
    )
    ax.set_title("Isolation Forest 异常评分分布（分数越低越异常）")
    ax.set_xlabel("异常评分 decision_function")
    ax.set_ylabel("图像数量")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "IsolationForest异常评分分布.png", dpi=150)
    plt.close(fig)


def plot_pca_projection(df: pd.DataFrame, X: np.ndarray) -> None:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = df["consensus_anomaly"].map({0: "#4C72B0", 1: "#C44E52"})
    ax.scatter(
        coords[:, 0], coords[:, 1], c=colors,
        s=12, alpha=0.75, edgecolors="none",
    )
    ax.set_title("异常图像 PCA 二维投影（红色为综合判定异常）")
    ax.set_xlabel("主成分 1")
    ax.set_ylabel("主成分 2")
    legend = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4C72B0", label="正常"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#C44E52", label="异常"),
    ]
    ax.legend(handles=legend)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "PCA二维投影异常分布.png", dpi=150)
    plt.close(fig)


def plot_feature_comparison(df: pd.DataFrame) -> None:
    """正常 vs 综合异常图像在关键数值特征上的分布对比。"""
    compare_cols = ["num_objects", "n_classes", "area_mean", "area_max"]
    long = df.melt(
        id_vars="consensus_anomaly", value_vars=compare_cols,
        var_name="feature", value_name="value",
    )
    long["consensus_anomaly"] = long["consensus_anomaly"].map(
        {0: "正常", 1: "异常"}
    )
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.boxplot(
        data=long, x="feature", y="value",
        hue="consensus_anomaly", palette="Set2", ax=ax,
    )
    ax.set_title("正常 / 异常图像关键特征分布对比")
    ax.set_xlabel("特征")
    ax.set_ylabel("标准化取值")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "正常与异常图像特征对比.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 摘要输出
# ---------------------------------------------------------------------------
def write_summary(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    total = len(df)
    total_anom = int(df["consensus_anomaly"].sum())
    by_split = (
        df.groupby("split")["consensus_anomaly"]
        .agg(["count", "sum"])
        .rename(columns={"count": "n_samples", "sum": "n_anomaly"})
    )
    by_split["anomaly_rate"] = (by_split["n_anomaly"] / by_split["n_samples"]).round(4)
    by_split = by_split.loc[SPLITS]

    # 典型异常画像：综合异常组相对正常组的均值差异
    anom = df[df["consensus_anomaly"] == 1]
    normal = df[df["consensus_anomaly"] == 0]
    profile: Dict[str, Dict[str, float]] = {}
    for col in NUM_COLS:
        profile[col] = {
            "anomaly_mean": round(float(anom[col].mean()), 4) if len(anom) else 0.0,
            "normal_mean": round(float(normal[col].mean()), 4) if len(normal) else 0.0,
        }

    payload = {
        "dataset_splits": SPLITS,
        "total_samples": int(total),
        "total_consensus_anomaly": total_anom,
        "consensus_anomaly_rate": round(total_anom / total, 4) if total else 0.0,
        "by_split": by_split.reset_index().to_dict(orient="records"),
        "method_summary": summary.to_dict(orient="records"),
        "hyperparameters": {
            "iforest_contamination": IF_CONTAMINATION,
            "dbscan_eps": DBSCAN_EPS,
            "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
            "iqr_k": IQR_K,
            "iqr_outlier_dim_threshold": IQR_OUTLIER_DIM_THRESHOLD,
            "vote_threshold": VOTE_THRESHOLD,
            "random_state": RANDOM_STATE,
        },
        "anomaly_profile": profile,
        "top_anomaly_images": anom[
            ["split", "image_filename", "vote_count",
             "iforest_score", "iqr_outlier_dims"]
        ].sort_values("vote_count", ascending=False).head(20).to_dict(orient="records"),
    }

    with open(SUM_DIR / "异常检测摘要.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Markdown 报告
    lines = [
        "# 异常检测模块结果摘要",
        "",
        "## 一、方法与口径",
        "",
        "- 仅在 **train** 训练集上拟合 IQR 阈值、孤立森林模型与 DBSCAN 核心样本结构，再对 valid、test 检测，避免信息泄漏。",
        f"- 方法：IQR 四分位阈值法（k={IQR_K}）、Isolation Forest（contamination={IF_CONTAMINATION}）、DBSCAN（eps={DBSCAN_EPS}, min_samples={DBSCAN_MIN_SAMPLES}）。",
        f"- IQR 稳健处理：某列四分位间距≈0 时回退「中位数 ± 3×标准差」区间；需 ≥{IQR_OUTLIER_DIM_THRESHOLD} 个维度同时越界才判为 IQR 异常。",
        f"- 综合判定：三种方法中不少于 {VOTE_THRESHOLD} 种判为异常即记为综合异常。",
        "",
        "## 二、整体结果",
        "",
        f"- 样本总数：**{total}**；综合异常：**{total_anom}**（异常率 {payload['consensus_anomaly_rate'] * 100:.2f}%）。",
        "",
        "| 数据集 | 样本数 | 异常数 | 异常率 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for _, row in by_split.reset_index().iterrows():
        lines.append(
            f"| {row['split']} | {int(row['n_samples'])} | {int(row['n_anomaly'])} | "
            f"{row['anomaly_rate'] * 100:.2f}% |"
        )

    lines += ["", "## 三、各方法分数据集异常率", "", "| 数据集 | 方法 | 样本数 | 异常数 | 异常率 |", "| --- | --- | ---: | ---: | ---: |"]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['split']} | {row['method']} | {int(row['n_samples'])} | "
            f"{int(row['n_anomaly'])} | {row['anomaly_rate'] * 100:.2f}% |"
        )

    lines += ["", "## 四、异常图像特征画像（标准化均值）", "", "| 特征 | 异常组均值 | 正常组均值 |", "| --- | ---: | ---: |"]
    for col, stat in profile.items():
        lines.append(f"| {col} | {stat['anomaly_mean']} | {stat['normal_mean']} |")

    lines += [
        "",
        "## 五、结论与建议",
        "",
        "- 异常图像主要表现为目标数量 / 类别数偏离主流、标注框面积或位置分布极端；建议人工复核综合投票异常且问题框计数较高的图像。",
        "- 各方法结果与明细表见 `output/tables/异常检测结果表.csv`，可视化见 `output/figures/`。",
        "",
    ]
    with open(SUM_DIR / "异常检测报告.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    for d in (FIG_DIR, TAB_DIR, SUM_DIR):
        d.mkdir(parents=True, exist_ok=True)

    df = load_feature_table()
    df = load_label_issue_counts(df)

    feat_cols = feature_columns(df)
    X = df[feat_cols].astype(float).values
    train_mask = df["split"] == "train"

    df = build_anomaly_table(df, X, train_mask)
    summary = summarize_methods(df)

    # 落盘结果表
    out_cols = [
        "split", "image_filename", "image",
        "num_objects", "n_classes", "area_mean", "area_max",
        "iqr_outlier_dims", "iqr_anomaly",
        "iforest_score", "iforest_anomaly",
        "dbscan_anomaly", "vote_count", "consensus_anomaly",
        "n_clipped", "n_tiny_area", "n_extreme_aspect", "n_issue_boxes",
    ]
    out_cols = [c for c in out_cols if c in df.columns]
    df[out_cols].to_csv(
        TAB_DIR / "异常检测结果表.csv", index=False, encoding="utf-8-sig"
    )
    summary.to_csv(
        TAB_DIR / "异常检测方法汇总表.csv", index=False, encoding="utf-8-sig"
    )

    # 可视化
    plot_anomaly_rate(summary)
    plot_iforest_score(df)
    plot_pca_projection(df, X)
    plot_feature_comparison(df)

    # 摘要
    write_summary(df, summary)

    print("[异常检测] 完成：")
    print(f"  - 结果表：{TAB_DIR / '异常检测结果表.csv'}")
    print(f"  - 汇总表：{TAB_DIR / '异常检测方法汇总表.csv'}")
    print(f"  - 图表目录：{FIG_DIR}")
    print(f"  - 摘要目录：{SUM_DIR}")


if __name__ == "__main__":
    main()
