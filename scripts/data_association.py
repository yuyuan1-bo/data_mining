# -*- coding: utf-8 -*-
"""模块 6：关联规则挖掘（负责人：胡雯）。"""
import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm

try:                      # networkx 仅用于关联规则网络图，缺失时跳过该图而不是让脚本报错
    import networkx as nx
except ImportError:
    nx = None

sns.set_style("whitegrid")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT_DIR / "data" / "archive" / "ROD-Dataset" / "dataset"
OUT_DIR = ROOT_DIR / "output"
FIG_DIR, TAB_DIR, SUM_DIR = OUT_DIR / "figures", OUT_DIR / "tables", OUT_DIR / "summary"
for _d in (FIG_DIR, TAB_DIR, SUM_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "valid", "test"]

# 关联规则参数：规则只在 train 上挖掘，valid/test 仅用于检验（不参与挖掘）
MIN_SUPPORT    = 0.002   # 频繁项集最小支持度；train 19,186 张图 ≈ 39 张图
MAX_ITEMSIZE   = 4       # 最大项集长度（单图最多 6 类，取 4 控制规则规模）
MIN_CONFIDENCE = 0.30    # 规则最小置信度
MIN_LIFT       = 1.0     # 只保留正相关规则（lift > 1）
HOLD_OUT_MIN_COUNT = 5   # 验证/测试集中规则前项至少出现 5 次才评价置信度
CONF_TOLERANCE = 0.15    # train 与 hold-out 置信度允许的最大漂移
TOP_N          = 20      # 控制台与摘要中展示的规则条数


def load_class_names():
    """读取 class_distribution.csv，返回按下标 0-24 排列的类别名。"""
    class_distribution = pd.read_csv(BASE_DIR / "class_distribution.csv")
    class_names = (class_distribution.dropna(subset=["class_id"])
                   .sort_values("class_id")["class_name"].tolist())
    return class_names


def load_presence_matrix(class_names):
    """读取预处理阶段的图像类别 0/1 透视图，返回图像索引表与布尔事务矩阵。"""
    presence_df = pd.read_csv(TAB_DIR / "图像类别透视图.csv")
    class_cols = [f"class_{i}" for i in range(len(class_names))]
    index_df = presence_df[["split", "image"]].reset_index(drop=True)
    matrix = presence_df[class_cols].to_numpy(dtype=bool)
    return index_df, matrix


def summarize_transactions(index_df, matrix):
    """统计各 split 的事务规模：空标注、单类别、多类别图像占比。"""
    split_arr = index_df["split"].to_numpy()
    n_classes_per_image = matrix.sum(axis=1)
    rows = []
    for split in SPLITS + ["全部"]:
        mask = np.ones(len(index_df), dtype=bool) if split == "全部" else split_arr == split
        counts = n_classes_per_image[mask]
        rows.append({
            "split": split,
            "n_images": int(mask.sum()),
            "n_empty": int((counts == 0).sum()),
            "n_single_class": int((counts == 1).sum()),
            "n_multi_class": int((counts >= 2).sum()),
            "multi_class_ratio": round(float((counts >= 2).mean()), 4),
            "mean_classes": round(float(counts.mean()), 4),
            "max_classes": int(counts.max()) if len(counts) else 0,
        })
    return pd.DataFrame(rows)


def build_class_support(index_df, matrix, class_names):
    """各类别在三个 split 中的图像级支持度（出现该类的图像数 / 该 split 图像数）。"""
    split_arr = index_df["split"].to_numpy()
    n_images = {split: int((split_arr == split).sum()) for split in SPLITS}
    rows = []
    for class_id, class_name in enumerate(class_names):
        row = {"class_id": class_id, "class_name": class_name}
        for split in SPLITS:
            count = int(matrix[split_arr == split, class_id].sum())
            row[f"{split}_count"] = count
            row[f"{split}_support"] = round(count / n_images[split], 6)
        total_count = int(matrix[:, class_id].sum())
        row["total_count"] = total_count
        row["total_support"] = round(total_count / len(index_df), 6)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_class_support(class_support_df):
    """25 类在三个 split 上的支持度对比（用于观察 split 一致性）。"""
    data = class_support_df.sort_values("train_support", ascending=True)
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(10, 11))
    for offset, split, color in zip([-0.27, 0.0, 0.27], SPLITS, ["#4c72b0", "#dd8452", "#55a868"]):
        ax.barh(y + offset, data[f"{split}_support"], height=0.25, color=color,
                edgecolor="black", linewidth=0.3, label=split)
    ax.set_yticks(y)
    ax.set_yticklabels(data["class_name"], fontsize=9)
    ax.set_xlabel("图像级支持度（出现该类的图像数 / 该 split 图像数）")
    ax.set_ylabel("类别名称")
    ax.set_title("ROD障碍物数据集各类别图像支持度（train / valid / test）")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ROD障碍物数据集各类别图像支持度对比图.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def mine_frequent_itemsets(matrix, min_support=MIN_SUPPORT, max_len=MAX_ITEMSIZE):
    """Apriori：在传入的事务矩阵上逐层生成频繁项集，返回 {frozenset(类别下标): 出现图像数}。

    本模块在 main 中只传入 train 的行，因此频繁项集与规则全部来自训练集。
    """
    n_images = matrix.shape[0]
    min_count = max(int(np.ceil(min_support * n_images)), 1)
    item_count = matrix.sum(axis=0)
    freq = {frozenset([int(i)]): int(item_count[i]) for i in np.where(item_count >= min_count)[0]}

    level = set(freq)
    size = 2
    while level and size <= max_len:
        prefix_group = {}
        for itemset in level:
            ordered = sorted(itemset)
            prefix_group.setdefault(tuple(ordered[:-1]), []).append(ordered)
        candidates = set()
        for group in prefix_group.values():
            for left, right in combinations(group, 2):
                candidates.add(frozenset(left + right[-1:]))

        next_level = set()
        for candidate in candidates:
            items = sorted(candidate)
            # Apriori 剪枝：任一 (k-1) 子集不频繁则整条候选不频繁
            if not all(frozenset(sub) in freq for sub in combinations(items, size - 1)):
                continue
            support_count = int((matrix[:, items].sum(axis=1) == size).sum())
            if support_count >= min_count:
                freq[candidate] = support_count
                next_level.add(candidate)
        level = next_level
        size += 1
    return freq


def count_itemsets_by_split(freq, index_df, matrix):
    """对每个频繁项集，统计其在 train/valid/test 中的出现图像数（用于跨 split 检验）。"""
    split_arr = index_df["split"].to_numpy()
    masks = {split: split_arr == split for split in SPLITS}
    counts = {}
    for itemset in freq:
        items = sorted(itemset)
        counts[itemset] = {split: int(matrix[masks[split]][:, items].all(axis=1).sum())
                           for split in SPLITS}
    return counts


def build_itemset_table(freq, counts, index_df, class_names):
    """整理频繁项集表：项集、长度、三个 split 的出现次数与支持度。"""
    split_arr = index_df["split"].to_numpy()
    n_images = {split: int((split_arr == split).sum()) for split in SPLITS}
    rows = []
    for itemset in freq:
        items = sorted(itemset)
        row = {"itemset": " + ".join(class_names[i] for i in items), "itemset_size": len(items)}
        for split in SPLITS:
            count = counts[itemset][split]
            row[f"{split}_count"] = count
            row[f"{split}_support"] = round(count / n_images[split], 6)
        rows.append(row)
    itemset_df = (pd.DataFrame(rows)
                  .sort_values(["itemset_size", "train_support"], ascending=[True, False])
                  .reset_index(drop=True))
    return itemset_df


def generate_rules(freq, counts, index_df, class_names):
    """由频繁项集生成关联规则，计算 support/confidence/lift/leverage/conviction 与 hold-out 表现。"""
    split_arr = index_df["split"].to_numpy()
    n_images = {split: int((split_arr == split).sum()) for split in SPLITS}
    rows = []
    for itemset, train_count in freq.items():
        if len(itemset) < 2:
            continue
        items = sorted(itemset)
        for size in range(1, len(items)):
            for antecedent_tuple in combinations(items, size):
                antecedent = frozenset(antecedent_tuple)
                consequent = itemset - antecedent

                support = train_count / n_images["train"]
                confidence = train_count / freq[antecedent]
                consequent_support = freq[consequent] / n_images["train"]
                lift = confidence / consequent_support
                if confidence < MIN_CONFIDENCE or lift <= MIN_LIFT:
                    continue

                leverage = support - (freq[antecedent] / n_images["train"]) * consequent_support
                conviction = ((1 - consequent_support) / (1 - confidence)
                              if confidence < 1 else np.inf)
                antecedent_text = " + ".join(class_names[i] for i in items if i in antecedent)
                consequent_text = " + ".join(class_names[i] for i in items if i in consequent)

                row = {
                    "antecedent": antecedent_text,
                    "consequent": consequent_text,
                    "rule": f"{antecedent_text} -> {consequent_text}",
                    "antecedent_size": len(antecedent),
                    "consequent_size": len(consequent),
                    "train_count": train_count,
                    "support": round(support, 6),
                    "confidence": round(confidence, 4),
                    "lift": round(lift, 4),
                    "leverage": round(leverage, 8),
                    "conviction": round(conviction, 4) if np.isfinite(conviction) else np.inf,
                }

                conf_shifts = []
                for split in ("valid", "test"):
                    both_count = counts[itemset][split]
                    antecedent_count = counts[antecedent][split]
                    consequent_count = counts[consequent][split]
                    hold_conf = both_count / antecedent_count if antecedent_count else np.nan
                    hold_cons_support = consequent_count / n_images[split]
                    row[f"{split}_count"] = both_count
                    row[f"{split}_antecedent_count"] = antecedent_count
                    row[f"{split}_support"] = round(both_count / n_images[split], 6)
                    row[f"{split}_confidence"] = (round(hold_conf, 4)
                                                  if np.isfinite(hold_conf) else np.nan)
                    row[f"{split}_lift"] = (round(hold_conf / hold_cons_support, 4)
                                            if antecedent_count and consequent_count else np.nan)
                    if antecedent_count >= HOLD_OUT_MIN_COUNT and np.isfinite(hold_conf):
                        conf_shifts.append(abs(hold_conf - confidence))

                row["max_conf_shift"] = round(max(conf_shifts), 4) if conf_shifts else np.nan

                issues = []
                if row["valid_count"] < HOLD_OUT_MIN_COUNT:
                    issues.append("valid样本不足")
                if row["test_count"] < HOLD_OUT_MIN_COUNT:
                    issues.append("test样本不足")
                if conf_shifts and max(conf_shifts) > CONF_TOLERANCE:
                    issues.append("置信度漂移")
                row["stability"] = "稳定" if not issues else ";".join(issues)
                rows.append(row)

    rules_df = (pd.DataFrame(rows)
                .sort_values(["lift", "confidence"], ascending=False)
                .reset_index(drop=True))
    rules_df.insert(0, "rank", np.arange(1, len(rules_df) + 1))
    return rules_df


def plot_itemset_support(itemset_df):
    """频繁项集：左图为各长度项集数量，右图为共现项集（长度≥2）支持度 Top15。"""
    size_count = itemset_df.groupby("itemset_size").size().reindex(
        range(1, MAX_ITEMSIZE + 1), fill_value=0)
    multi_df = (itemset_df[itemset_df["itemset_size"] >= 2]
                .nlargest(15, "train_support")
                .sort_values("train_support", ascending=True))

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1, 1.6]})
    axes[0].bar(size_count.index.astype(str), size_count.values, color="#4c72b0",
                edgecolor="black", alpha=0.8)
    for x, value in enumerate(size_count.values):
        axes[0].text(x, value + 1, str(value), ha="center", fontsize=9)
    axes[0].set_xlabel("项集长度（类别数）")
    axes[0].set_ylabel("频繁项集数量")
    axes[0].set_title(f"频繁项集数量分布（min_support={MIN_SUPPORT}）")

    if len(multi_df):
        axes[1].barh(multi_df["itemset"], multi_df["train_support"], color="#dd8452",
                     edgecolor="black", alpha=0.8)
        for y, value in enumerate(multi_df["train_support"]):
            axes[1].text(value + 0.00005, y, f"{value:.4f}", va="center", fontsize=8)
        axes[1].set_xlabel("train 支持度")
        axes[1].set_ylabel("共现类别组合")
        axes[1].set_title("共现频繁项集支持度 Top15（长度≥2）")
        axes[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ROD障碍物数据集频繁项集支持度分布图.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_rule_scatter(rules_df):
    """规则整体分布：支持度 × 置信度，颜色表示提升度，标注提升度最高的 3 条规则。"""
    if len(rules_df) == 0:
        print("无满足阈值的关联规则，跳过散点图")
        return
    fig, ax = plt.subplots(figsize=(11, 7))
    scatter = ax.scatter(rules_df["support"], rules_df["confidence"],
                         s=np.clip(rules_df["lift"] * 3, 20, 260),
                         c=rules_df["lift"], cmap="viridis", alpha=0.85,
                         edgecolor="black", linewidth=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("规则支持度 support（对数轴）")
    ax.set_ylabel("规则置信度 confidence")
    ax.set_title("ROD障碍物数据集关联规则分布（点大小与颜色均表示提升度 lift）")
    fig.colorbar(scatter, ax=ax, label="提升度 lift")
    offsets = [(10, 10), (10, -22), (-10, 18)]
    for (_, record), offset in zip(rules_df.nlargest(3, "lift").iterrows(), offsets):
        ax.annotate(record["rule"], (record["support"], record["confidence"]),
                    fontsize=7, xytext=offset, textcoords="offset points",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ROD障碍物数据集关联规则支持度-置信度散点图.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_rule_network(rules_df, class_support_df):
    """关联规则网络图：把每条规则拆成「前项类别 → 后项类别」的边后聚合（取同向最大指标），
    节点大小∝类别图像支持度，边宽∝置信度，边色∝提升度（对数色标）。"""
    if len(rules_df) == 0:
        print("无满足阈值的关联规则，跳过关联规则网络图")
        return
    if nx is None:
        print("未安装 networkx，跳过关联规则网络图（pip install networkx 后可生成）")
        return

    support_map = dict(zip(class_support_df["class_name"], class_support_df["total_support"]))
    graph = nx.DiGraph()
    for _, record in rules_df.iterrows():
        for antecedent in record["antecedent"].split(" + "):
            for consequent in record["consequent"].split(" + "):
                if antecedent == consequent:
                    continue
                confidence, lift = float(record["confidence"]), float(record["lift"])
                edge = graph.get_edge_data(antecedent, consequent)
                if edge is None:
                    graph.add_edge(antecedent, consequent, confidence=confidence, lift=lift)
                else:
                    edge["confidence"] = max(edge["confidence"], confidence)
                    edge["lift"] = max(edge["lift"], lift)

    positions = nx.spring_layout(graph, seed=20,
                                 k=1.6 / np.sqrt(graph.number_of_nodes()), iterations=500)
    # 边过密时只保留提升度最高的 20 条类别对，避免网络图难以辨认
    if graph.number_of_edges() > 20:
        weak_edges = sorted(graph.edges(data=True), key=lambda e: e[2]["lift"])[:-20]
        graph.remove_edges_from([(u, v) for u, v, _ in weak_edges])
        graph.remove_nodes_from([node for node in list(graph.nodes()) if graph.degree(node) == 0])
        positions = nx.spring_layout(graph, seed=20,
                                     k=1.6 / np.sqrt(graph.number_of_nodes()), iterations=500)

    lifts = np.array([graph[u][v]["lift"] for u, v in graph.edges()], dtype=float)
    confidences = np.array([graph[u][v]["confidence"] for u, v in graph.edges()], dtype=float)
    norm = LogNorm(vmin=max(float(lifts.min()), 1.0), vmax=float(lifts.max()))
    cmap = plt.cm.plasma

    fig, ax = plt.subplots(figsize=(13, 10))
    node_sizes = [500 + 15000 * support_map.get(node, 0.0) for node in graph.nodes()]
    nx.draw_networkx_nodes(graph, positions, ax=ax, node_size=node_sizes,
                           node_color="#4c72b0", edgecolors="black",
                           linewidths=0.8, alpha=0.9)
    nx.draw_networkx_edges(graph, positions, ax=ax,
                           width=0.8 + 4 * confidences,
                           edge_color=[cmap(norm(value)) for value in lifts],
                           arrowsize=13, arrowstyle="-|>",
                           connectionstyle="arc3,rad=0.1")
    nx.draw_networkx_labels(graph, positions, ax=ax, font_size=9,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                      ec="none", alpha=0.75))
    colorbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax,
                            shrink=0.75, label="提升度 lift（对数色标）")
    colorbar.set_ticks([10, 20, 30, 40, 50, 60, 70])
    colorbar.set_ticklabels(["10", "20", "30", "40", "50", "60", "70"])
    ax.set_title("ROD障碍物数据集关联规则网络图\n"
                 "（仅展示提升度最高的 20 条类别对边；节点大小∝类别图像支持度，"
                 "边宽∝置信度，边色∝提升度）")
    ax.margins(0.08)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ROD障碍物数据集关联规则网络图.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_summary(transaction_df, class_support_df, itemset_df, rules_df):
    """把关联规则挖掘的参数、结论与 Top 规则写入 output/summary（JSON + Markdown）。"""
    multi_df = itemset_df[itemset_df["itemset_size"] >= 2]
    stable_df = rules_df[rules_df["stability"] == "稳定"] if len(rules_df) else rules_df
    total_images = int(transaction_df.loc[transaction_df["split"] == "全部", "n_images"].iloc[0])
    multi_images = int(transaction_df.loc[transaction_df["split"] == "全部", "n_multi_class"].iloc[0])
    n_train = int(transaction_df.loc[transaction_df["split"] == "train", "n_images"].iloc[0])
    n_valid = int(transaction_df.loc[transaction_df["split"] == "valid", "n_images"].iloc[0])
    n_test = int(transaction_df.loc[transaction_df["split"] == "test", "n_images"].iloc[0])

    top_rules = []
    for _, record in rules_df.head(TOP_N).iterrows():
        top_rules.append({
            "rank": int(record["rank"]),
            "rule": record["rule"],
            "support": float(record["support"]),
            "confidence": float(record["confidence"]),
            "lift": float(record["lift"]),
            "train_count": int(record["train_count"]),
            "valid_confidence": None if pd.isna(record["valid_confidence"]) else float(record["valid_confidence"]),
            "test_confidence": None if pd.isna(record["test_confidence"]) else float(record["test_confidence"]),
            "stability": record["stability"],
        })

    summary = {
        "模块": "模块 6：关联规则挖掘",
        "负责人": "胡雯",
        "脚本": "scripts/data_association.py",
        "数据口径": {
            "事务定义": "一张图像 = 一条事务，事务项 = 该图像标注中出现的障碍物类别",
            "输入": "output/tables/图像类别透视图.csv（24,326 张图像的 25 类 0/1 矩阵）",
            "挖掘集": "train（19,186 张图像）",
            "检验集": "valid（3,511 张）与 test（1,629 张），只做规则支持度/置信度检验，不参与挖掘",
            "支持度分母": "该 split 的图像总数（空标注图像计入分母）",
        },
        "参数": {
            "MIN_SUPPORT": MIN_SUPPORT,
            "min_support_count_train": int(np.ceil(MIN_SUPPORT * n_train)),
            "MAX_ITEMSIZE": MAX_ITEMSIZE,
            "MIN_CONFIDENCE": MIN_CONFIDENCE,
            "MIN_LIFT": MIN_LIFT,
            "HOLD_OUT_MIN_COUNT": HOLD_OUT_MIN_COUNT,
            "CONF_TOLERANCE": CONF_TOLERANCE,
        },
        "事务规模": {
            "图像总数": total_images,
            "多类别图像数": multi_images,
            "多类别图像占比": round(multi_images / total_images, 4),
        },
        "频繁项集": {
            "总数": int(len(itemset_df)),
            "按长度": {int(k): int(v) for k, v in itemset_df.groupby("itemset_size").size().items()},
            "共现项集数_长度大于等于2": int(len(multi_df)),
            "支持度最高项集": multi_df.nlargest(5, "train_support")["itemset"].tolist(),
        },
        "关联规则": {
            "保留规则数": int(len(rules_df)),
            "单前项规则数": int((rules_df["antecedent_size"] == 1).sum()) if len(rules_df) else 0,
            "lift最高": float(rules_df["lift"].max()) if len(rules_df) else 0.0,
            "confidence最高": float(rules_df["confidence"].max()) if len(rules_df) else 0.0,
            "hold_out稳定规则数": int(len(stable_df)),
            "hold_out稳定规则占比": round(len(stable_df) / len(rules_df), 4) if len(rules_df) else 0.0,
        },
        "Top关联规则": top_rules,
        "产物": {
            "tables": ["图像事务规模统计表.csv", "类别图像支持度表.csv",
                       "频繁项集表.csv", "关联规则表.csv"],
            "figures": ["ROD障碍物数据集各类别图像支持度对比图.png",
                        "ROD障碍物数据集频繁项集支持度分布图.png",
                        "ROD障碍物数据集关联规则支持度-置信度散点图.png",
                        "ROD障碍物数据集关联规则网络图.png"],
            "summary": ["关联规则挖掘摘要.json", "关联规则挖掘报告.md"],
        },
    }

    with open(SUM_DIR / "关联规则挖掘摘要.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    top_table = rules_df.head(15)[["rank", "rule", "support", "confidence", "lift", "stability"]]
    lines = [
        "# ROD 障碍物数据集关联规则挖掘报告",
        "",
        "> 模块 6 · 负责人：胡雯 · 脚本：`scripts/data_association.py`",
        "",
        "## 1. 数据与口径",
        "",
        f"- 事务定义：一张图像视为一条事务，事务项为该图像出现的障碍物类别（共 {len(class_support_df)} 类）。",
        f"- 输入：`output/tables/图像类别透视图.csv`，{total_images:,} 张图像 × "
        f"{len(class_support_df)} 类 0/1 矩阵。",
        f"- 挖掘集：**train（{n_train:,} 张）**；检验集：**valid（{n_valid:,} 张）**、"
        f"**test（{n_test:,} 张）**，hold-out 只用于检验规则，不参与挖掘。",
        f"- 支持度分母为该 split 的图像总数（空标注图像计入分母，与 EDA 中共现支持度口径一致）。",
        f"- 单类别图像占绝对多数：多类别图像仅 {multi_images:,} 张（{multi_images / total_images:.2%}），"
        "因此共现类规则的支持度天然偏低，评价时应以 lift 与置信度为主。",
        "",
        "## 2. 方法",
        "",
        f"- 算法：Apriori 逐层挖掘频繁项集（min_support={MIN_SUPPORT}，等价 train ≈ "
        f"{int(np.ceil(MIN_SUPPORT * n_train))} 张图像，最大项集长度 {MAX_ITEMSIZE}）。",
        f"- 规则筛选：置信度 ≥ {MIN_CONFIDENCE} 且 lift > {MIN_LIFT}。",
        "- 指标：support（P(X∪Y)）、confidence（P(Y|X)）、lift（置信度 / P(Y)）、"
        "leverage、conviction。",
        f"- 稳定性判定：valid/test 中规则整体出现次数 ≥ {HOLD_OUT_MIN_COUNT} 且置信度漂移 ≤ "
        f"{CONF_TOLERANCE}，否则标记为样本不足或置信度漂移。",
        "",
        "## 3. 事务规模",
        "",
        "```",
        transaction_df.to_string(index=False),
        "```",
        "",
        "## 4. 频繁项集",
        "",
        f"- 共 {len(itemset_df)} 个频繁项集，其中长度 ≥ 2 的共现项集 {len(multi_df)} 个。",
        f"- 各长度项集数量：{summary['频繁项集']['按长度']}。",
        f"- 支持度最高的共现项集：{'；'.join(summary['频繁项集']['支持度最高项集'])}。",
        "",
        "## 5. 关联规则 Top 15",
        "",
        "```",
        top_table.to_string(index=False),
        "```",
        "",
        "### 5.1 在 valid / test 上稳定复现的规则",
        "",
        "```",
        (stable_df.head(10)[["rule", "support", "confidence", "lift",
                             "valid_confidence", "test_confidence"]].to_string(index=False)
         if len(stable_df) else "无同时满足样本量与置信度漂移要求的规则"),
        "```",
        "",
        "## 6. 跨 split 稳定性",
        "",
        f"- 保留规则 {len(rules_df)} 条，其中 {len(stable_df)} 条在 valid/test 上稳定复现"
        f"（{len(stable_df) / len(rules_df):.1%}）。" if len(rules_df) else "- 无满足阈值的规则。",
        "- 不稳定规则大多是支持度极低的长项集规则（train 中仅 40~60 张图），"
        "在 valid/test 中出现次数不足 5 次，属于小样本放大效应，不宜直接用于业务决策。",
        "",
        "## 7. 结论与注意事项",
        "",
        "1. 场景共现结构清晰：道路类组合（如 Road / Electrical Pole / Tree / Motorcycle）"
        "具有极高的 lift，说明这些类别在街道场景中成组出现。",
        "2. 单类别图像占 96% 以上，关联规则整体支持度偏低（最高约 1.6%），"
        "规则更适合描述场景组合，而非直接做推荐或补全标注。",
        "3. 关联规则只反映共现，不代表因果；标注规范（如 Car 图中不再标注 Manhole）会影响规则方向。",
        "4. train 挖掘 + valid/test 检验的组合可避免用同一批数据既挖规则又评价规则造成的乐观偏差。",
        "",
        "## 8. 产物",
        "",
        "- 表：`图像事务规模统计表.csv`、`类别图像支持度表.csv`、`频繁项集表.csv`、`关联规则表.csv`",
        "- 图：`各类别图像支持度对比图`、`频繁项集支持度分布图`、"
        "`关联规则支持度-置信度散点图`、`关联规则网络图`",
        "- 摘要：`关联规则挖掘摘要.json`（本文件为 `关联规则挖掘报告.md`）",
        "",
    ]
    (SUM_DIR / "关联规则挖掘报告.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print("=" * 100)
    print("ROD障碍物数据集(YOLO 室内/室外环境及街道景观障碍检测数据集)————模块6：关联规则挖掘")
    print("=" * 100)

    class_names = load_class_names()
    index_df, matrix = load_presence_matrix(class_names)
    print(f"读取图像事务 {len(index_df):,} 条，类别数 {len(class_names)}；")
    print("事务定义：一张图像 = 一条事务，事务项 = 该图出现的障碍物类别；")
    print(f"规则仅在 train 上挖掘，valid / test 只用于检验；支持度分母 = 该 split 图像总数。")

    transaction_df = summarize_transactions(index_df, matrix)
    transaction_df.to_csv(TAB_DIR / "图像事务规模统计表.csv", index=False, encoding="utf-8-sig")
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集的图像事务规模统计：")
    print("=" * 100)
    print(transaction_df.to_string(index=False))

    class_support_df = build_class_support(index_df, matrix, class_names)
    class_support_df.to_csv(TAB_DIR / "类别图像支持度表.csv", index=False, encoding="utf-8-sig")
    plot_class_support(class_support_df)
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集各类别图像支持度（按 train 排序，前 10 类）：")
    print("=" * 100)
    print(class_support_df.sort_values("train_support", ascending=False)
          .head(10)[["class_id", "class_name", "train_support", "valid_support", "test_support"]]
          .to_string(index=False))

    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集的频繁项集挖掘（Apriori，仅 train）")
    print("=" * 100)
    freq = mine_frequent_itemsets(matrix[(index_df["split"] == "train").to_numpy()])
    counts = count_itemsets_by_split(freq, index_df, matrix)
    itemset_df = build_itemset_table(freq, counts, index_df, class_names)
    itemset_df.to_csv(TAB_DIR / "频繁项集表.csv", index=False, encoding="utf-8-sig")
    size_counts = itemset_df.groupby("itemset_size").size()
    n_train = int((index_df["split"] == "train").sum())
    print(f"参数：min_support={MIN_SUPPORT}（train 至少 {int(np.ceil(MIN_SUPPORT * n_train))} 张图像），"
          f"max_itemsize={MAX_ITEMSIZE}")
    print(f"共挖掘到频繁项集 {len(itemset_df)} 个，按长度分布："
          f"{ {int(k): int(v) for k, v in size_counts.items()} }")
    print("共现频繁项集（长度≥2）支持度前 10：")
    print(itemset_df[itemset_df["itemset_size"] >= 2]
          .nlargest(10, "train_support")[["itemset", "itemset_size", "train_count",
                                          "train_support", "valid_support", "test_support"]]
          .to_string(index=False))

    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集的关联规则生成与跨 split 检验")
    print("=" * 100)
    rules_df = generate_rules(freq, counts, index_df, class_names)
    rules_df.to_csv(TAB_DIR / "关联规则表.csv", index=False, encoding="utf-8-sig")
    if len(rules_df) == 0:
        print("没有满足置信度与提升度阈值的关联规则。")
    else:
        print(f"参数：min_confidence={MIN_CONFIDENCE}，min_lift={MIN_LIFT}；"
              f"保留规则 {len(rules_df)} 条（单前项规则 "
              f"{int((rules_df['antecedent_size'] == 1).sum())} 条）。")
        stable_ratio = (rules_df["stability"] == "稳定").mean()
        print(f"valid/test 上稳定复现的规则 {int((rules_df['stability'] == '稳定').sum())} 条，"
              f"占比 {stable_ratio:.1%}。")
        print(f"提升度最高的 {TOP_N} 条规则：")
        print(rules_df.head(TOP_N)[["rank", "rule", "support", "confidence", "lift",
                                    "valid_confidence", "test_confidence", "stability"]]
              .to_string(index=False))

    plot_itemset_support(itemset_df)
    plot_rule_scatter(rules_df)
    plot_rule_network(rules_df, class_support_df)

    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集关联规则的摘要输出")
    print("=" * 100)
    summary = save_summary(transaction_df, class_support_df, itemset_df, rules_df)
    print("已写入 output/summary/关联规则挖掘摘要.json 与 output/summary/关联规则挖掘报告.md")
    print("out tables -> 图像事务规模统计表.csv / 类别图像支持度表.csv / 频繁项集表.csv / 关联规则表.csv")
    print(f"figures    -> {FIG_DIR}")