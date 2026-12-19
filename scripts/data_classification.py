# -*- coding: utf-8 -*-
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
#local_binary_pattern（简称 LBP，局部二值模式）：拿图片里每一个像素当中心，对比它周围一圈邻域像素的明暗大小，生成一串二进制编码，这个编码就代表这块区域的纹理特点。最后把整张图所有位置的 LBP 统计成直方图，就变成这张图的纹理特征向量，可以给分类器做输入。
from skimage.feature import hog, local_binary_pattern
from joblib import dump, load

from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
#`balanced_accuracy_score`：平衡准确率，先分别算出每一类的召回率再取平均，适合类别不平衡，避免大类
#`precision_recall_fscore_support`：一次性输出精确率、召回率、F1、support（该类真实样本数量）
#`roc_auc_score`：ROC 曲线下面积，衡量二分类模型区分正负样本的能力，越接近 1 效果越好
#`precision_recall_curve`：生成 PR（精确率 - 召回率）曲线，适合不平衡样本
#`average_precision_score`：平均精度，PR 曲线下面积，不平衡二分类常from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score,
                             precision_recall_fscore_support, roc_auc_score,
                             confusion_matrix, hamming_loss, roc_curve, auc,
                             precision_recall_curve, average_precision_score)
warnings.filterwarnings("ignore")

BASE_DIR = Path(r"D:/NCU/数据挖掘/期末大作业/CourseProjectforDataMining/data/archive/ROD-Dataset/dataset")
OUT_DIR  = Path(r"D:/NCU/数据挖掘/期末大作业/CourseProjectforDataMining/output")
FIG_DIR, TAB_DIR, FEAT_DIR = OUT_DIR / "figures", OUT_DIR / "tables", OUT_DIR / "features"
for _d in (FIG_DIR, TAB_DIR, FEAT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "valid", "test"]
CLASS_NAMES = ['Bike', 'Building', 'Car', 'Person', 'Stairs', 'Traffic sign',
               'Electrical Pole', 'Road', 'Motorcycle', 'Dustbin', 'Dog', 'Manhole',
               'Tree', 'Guard rail', 'Pedestrian crosswalk', 'Truck', 'Bus', 'Bench',
               'Traffic Cone', 'Fire hydrant', 'Teraffic Barrel', 'Plant Pot',
               'Electrical Box', 'Chair', 'Bicycle Rack']
N_CLASSES = len(CLASS_NAMES)

# 25→7 粗分类：按语义把细类合并，类内外观与功能更接近
COARSE_MAP = {0: 0, 2: 0, 8: 0, 15: 0, 16: 0,
              3: 1, 10: 1,
              1: 2, 4: 2,
              5: 3, 13: 3, 14: 3, 18: 3, 20: 3, 24: 3,
              6: 4, 9: 4, 11: 4, 17: 4, 19: 4, 21: 4, 22: 4, 23: 4,
              7: 5, 12: 6}
COARSE_NAMES = ["交通工具", "道路使用者", "建筑设施", "交通设施", "城市设施", "道路", "自然植被"]
RANDOM_STATE = 42

# 传统手工特征参数：64×64 子图统一缩放
IMG_SIZE = 64
HOG_PIXELS = (8, 8)
HOG_CELLS = (2, 2)
#hog在划分时将梯度方向划分为 9 个方向区间[一般梯度整体区间的取值范围是(0-180)]
#这里面梯度的大小表示亮度的变化，梯度的方向是指亮度增加最快的那个角度
HOG_ORI = 9
#bin指的是 LBP 纹理直方图的分箱数量，把 LBP 编码统计到 16 个区间里
#原理:一张图片的每个像素都要计算一次LBP编码值，统计所有LBP编码出现的频次，做成直方图
HIST_BINS = 16
PCA_DIM = 200
TRAIN_MAX_PER_CLASS = 800

sns.set_style("whitegrid")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

def require_columns(df, needed, name):
    miss = [c for c in needed if c not in df.columns]
    if miss:
        raise ValueError(f"{name} 缺少列: {miss}；实际列: {list(df.columns)}")


def load_classification_tables():
    feats = pd.read_csv(TAB_DIR / "图像级特征表_标准化.csv", encoding="utf-8-sig")
    pres = pd.read_csv(TAB_DIR / "图像类别透视图.csv", encoding="utf-8-sig")
    anom = pd.read_csv(TAB_DIR / "异常检测结果表.csv", encoding="utf-8-sig")
    box = pd.read_csv(TAB_DIR / "清洗后图像标注框信息表.csv", encoding="utf-8-sig")

    ycols = [f"class_{i}" for i in range(N_CLASSES)]
    require_columns(feats, ["split", "image"], "图像级特征表_标准化")
    require_columns(pres, ["split", "image"] + ycols, "图像类别透视图")
    require_columns(anom, ["split", "image", "consensus_anomaly"], "异常检测结果表")
    require_columns(box, ["split", "image", "class_id", "cx", "cy", "w", "h"],"清洗后图像标注框信息表")

    anom = anom[["split", "image", "consensus_anomaly"]].copy()
    anom["consensus_anomaly"] = anom["consensus_anomaly"].astype(int)

    #validate用来检查合并两边的键（这里是 `split`+`image`）是不是符合你预期的对应关系
    #值为one_to_one表示左边表和右边表的组合键都只能出现一次，一一对应；只要任意一边出现重复键，直接报错
    df = feats.merge(anom, on=["split", "image"], how="left", validate="one_to_one")
    df = df.merge(pres[["split", "image"] + ycols],on=["split", "image"], how="left", validate="one_to_one")
    #any是每一行都判断是不是为空，只要有一行为空，就抛出错误
    if df["consensus_anomaly"].isna().any():
        raise ValueError("consensus_anomaly 存在缺失，无法构造异常二分类标签")
    if df[ycols].isna().any().any():
        raise ValueError("图像类别透视图存在缺失，无法构造场景多标签")

    stat_cols = [c for c in ["num_objects", "area_mean", "area_max","area_std", "cx_mean", "cy_mean", "cx_std", "cy_std"]if c in df.columns]
    box = box.dropna(subset=["class_id", "cx", "cy", "w", "h"]).copy()
    box["class_id"] = box["class_id"].astype(int)
    box = box[(box["class_id"] >= 0) & (box["class_id"] < N_CLASSES)].copy()
    box["area"] = box["w"] * box["h"]
    box["aspect"] = (box["w"] / box["h"].replace(0, np.nan)).fillna(0)
    return df, box, stat_cols

def imread_cn(path):
    """中文路径安全读图：np.fromfile + cv2.imdecode，返回 BGR 数组或 None。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

def extract_hog(bgr):
    #`feature_vector=True`：把所有 block 的 HOG 直方图拉直、拼接成一维长向量
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    #返回一个`1764` 维HOG向量
    return hog(gray, orientations=HOG_ORI, pixels_per_cell=HOG_PIXELS,cells_per_block=HOG_CELLS, block_norm="L2-Hys",feature_vector=True, channel_axis=None).astype(np.float32)

def extract_color_hist(bgr, bins=HIST_BINS):
    #H:色相，S:饱和度，V:明度/亮度
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    feats = []
    ranges = [0, 180, 0, 256, 0, 256]
    for ch in range(3):
        #calcHist：计算单通道（H/S/V）的直方图，统计这个通道里像素值落在各个区间的数量并返回
        hist = cv2.calcHist([hsv], [ch], None, [bins], ranges[2 * ch:2 * ch + 2])
        #normalize：让直方图所有值加起来总和等于 1。把像素计数转为占比，消除图片大小不一样带来的影响
        cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
        feats.append(hist.flatten())
    return np.concatenate(feats).astype(np.float32)

def extract_lbp(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    feats = []
    for P, R in [(8, 1), (16, 2)]:
        #method设置LBP模式，"uniform"是均匀LB的意思
        lbp = local_binary_pattern(gray, P=P, R=R, method="uniform")
        #lbp.ravel()：把二维 LBP 矩阵摊平成一维数组，方便统计
        hist, _ = np.histogram(lbp.ravel(), bins=P + 2, range=(0, P + 2))
        hist = hist.astype(np.float32)
        if hist.sum() > 0:
            hist /= hist.sum()
        feats.append(hist)
    #返回一个28维的向量
    return np.concatenate(feats).astype(np.float32)

def extract_visual_feature(bgr):
    return np.concatenate([extract_hog(bgr), extract_color_hist(bgr), extract_lbp(bgr)])

def build_scene_visual_features(df):
    """整图视觉特征：原图 resize 到 64×64 后提取 HOG+HSV+LBP，带缓存。"""
    cache = FEAT_DIR / "scene_visual_features.joblib"
    if cache.exists():
        X, key_df = load(cache)
    else:
        X_list, keys = [], []
        #itertuples在这里就是把每一行的split给split变量，image给image变量
        for split, image in df[["split", "image"]].itertuples(index=False, name=None):
            img = imread_cn(BASE_DIR / split / "images" / f"{image}.jpg")
            if img is None:
                continue
            img64 = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            X_list.append(extract_visual_feature(img64))
            keys.append((split, str(image)))
        if not X_list:
            raise ValueError("整图视觉特征提取失败：没有可解码的图像")
        X = np.vstack(X_list).astype(np.float32)
        key_df = pd.DataFrame(keys, columns=["split", "image"])
        dump((X, key_df), cache)

    key_df = key_df.copy()
    key_df["__pos"] = np.arange(len(key_df))
    pos = key_df.set_index(["split", "image"])["__pos"].to_dict()
    idx = [pos[(s, i)] for s, i in df[["split", "image"]].itertuples(index=False, name=None)]
    return X[idx]

def scale_pca_by_split(Xtr, Xva, Xte, pca_dim=PCA_DIM):
    """StandardScaler 与 PCA 只在 train 上 fit，valid/test 仅 transform。"""
    scaler = StandardScaler().fit(Xtr)
    parts = [scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)]
    pca, evr = None, 1.0
    #如果X数据的特征列原本就小于pca_dim，那就不需要进行pca降维
    if pca_dim and pca_dim < Xtr.shape[1]:
        pca = PCA(n_components=pca_dim, random_state=RANDOM_STATE).fit(parts[0])
        parts = [pca.transform(p) for p in parts]
        evr = float(pca.explained_variance_ratio_.sum())
    return parts[0], parts[1], parts[2], pca, evr

def binary_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, zero_division=0)

def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", zero_division=0)

def select_by_valid(candidates, Xtr, ytr, Xva, yva, score_fn, task_name):
    """在 train 上训练候选，在 valid 上按 score_fn 选优；test 不参与选择。"""
    rows, best = [], None
    for name, estimator in candidates:
        model = clone(estimator).fit(Xtr, ytr)
        pred = model.predict(Xva)
        score = score_fn(yva, pred)
        rows.append({"候选": name, "验证集得分": round(score, 6)})
        if best is None or score > best[0]:
            best = (score, name, model)
    table = pd.DataFrame(rows)
    #在数组的第0列插入一个列名为任务的列，里面的值全是task_name
    table.insert(0, "任务", task_name)
    print(f"[{task_name}] 验证集模型选择:")
    print(table.to_string(index=False))
    return best[2], best[1], table


def best_f1_threshold(y_true, proba, name=None):
    """在验证集上搜索使 F1 最大的概率阈值；test 不参与，避免阈值泄漏。"""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    # np.divide是做除法的意思，这里做除法正好是F1值计算公式
    # out=np.zeros_like(prec)表示输出一个与prec形状相同的矩阵，刚开始全部填充0
    # where表示当分母>0即(prec + rec) > 0时才用公式算出f1值，再在out把对应位置变成f1值
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    # precision_recall_curve 的曲线点比阈值多一个（末端无阈值），取前 len(thr) 个对齐
    f1_curve = f1[:-1]
    i = int(np.argmax(f1[:-1]))

    line_color = "#4C72B0"
    point_color = "#dd8452"
    plt.figure(figsize=(8, 4))
    plt.plot(thr, f1_curve, marker='.', linewidth=1.2, color=line_color, label="F1")
    plt.scatter(thr[i], f1_curve[i], c=point_color, s=70, zorder=5,label=f"最优阈值={thr[i]:.3f}, F1={f1_curve[i]:.3f}")
    plt.xlabel("阈值 threshold")
    plt.ylabel("F1 score")
    plt.title(f"{name}验证集：阈值 - F1 变化折线")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}验证集：阈值 - F1 变化折线", dpi=200)
    plt.show()

    return float(thr[i]), float(f1[i])

def plot_confusion(y_true, y_pred, labels, names, filename, title):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.6), max(6, len(labels) * 0.55)))
    sns.heatmap(cm, annot=True, cmap="Blues", xticklabels=names,yticklabels=names, ax=ax)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=150)
    plt.close()
    return cm

def run_anomaly_binary(df):
    y = df["consensus_anomaly"].values.astype(int)
    masks = {s:(df["split"] == s).values for s in SPLITS}
    ytr, yva, yte = y[masks["train"]], y[masks["valid"]], y[masks["test"]]

    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集分类模块————异常图像二分类")
    print("=" * 100)
    print(f"经统计，ROD障碍物数据集异常二分类任务中train(训练集)有{len(ytr)}条数据，valid(验证集)有{len(yva)}条数据， test(测试集)有{len(yte)}条数据")
    print(f"输入特征为整图HOG+HSV+LBP视觉特征，PCA降至{PCA_DIM}维")
    print(f"train(训练集)中正例数{int(ytr.sum())}，正例率{ytr.mean():.4f}")

    Xvis = build_scene_visual_features(df)
    Xtr, Xva, Xte, _, evr = scale_pca_by_split(Xvis[masks["train"]], Xvis[masks["valid"]], Xvis[masks["test"]], PCA_DIM)

    #LogisticRegression（逻辑回归）--LR:z=w0+w1x1+w2x2+w3x3...后面再算sigmoid得到概率
    #C：正则化，设置惩罚系数，C 越小，惩罚越重，权重会被压得更小，（即C越小，w越小）
    #class_weight="balanced：自动根据各类样本数量调整权重，样本少的类别权重更高，缓解类别不平衡问题。
    #
    candidates = [
        ("LR-C0.1", LogisticRegression(C=0.1, max_iter=2000,class_weight="balanced", random_state=RANDOM_STATE)),
        ("LR-C1", LogisticRegression(C=1.0, max_iter=2000,class_weight="balanced", random_state=RANDOM_STATE)),
        ("LR-C10", LogisticRegression(C=10.0, max_iter=2000,class_weight="balanced", random_state=RANDOM_STATE)),
    ]
    model, chosen, sel = select_by_valid(candidates, Xtr, ytr, Xva, yva, binary_f1, "异常二分类")
    sel.to_csv(TAB_DIR / "异常二分类_验证集模型选择表.csv",index=False, encoding="utf-8-sig")

    # 阈值优化：在 valid 上按 F1 选最优阈值，再固定用于 test（test 不参与选阈值）
    #predict_proba：输出形状 (样本数量, 2)的数组，每一行[类别0概率, 类别1概率]
    val_proba = model.predict_proba(Xva)[:, 1]
    threshold, val_f1 = best_f1_threshold(yva, val_proba,"异常二分类")
    proba = model.predict_proba(Xte)[:, 1]
    pred = (proba >= threshold).astype(int)

    res = pd.DataFrame([{
        "任务": "异常二分类", "特征": "整图视觉特征PCA200", "验证集选中": chosen,
        "决策阈值": round(threshold, 4), "验证集F1": round(val_f1, 4),
        "accuracy": round(accuracy_score(yte, pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(yte, pred), 4),
        "precision": round(precision_score(yte, pred, zero_division=0), 4),
        "recall": round(recall_score(yte, pred, zero_division=0), 4),
        "f1": round(f1_score(yte, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(yte, proba), 4)}])
    res.to_csv(TAB_DIR / "异常二分类_评估表.csv", index=False, encoding="utf-8-sig")
    plot_confusion(yte, pred, [0, 1], ["正常", "异常"],"异常二分类_混淆矩阵.png", "异常二分类混淆矩阵")

    #model.coef_存储模型训练学习得到的权重系数，看每个特征对预测结果的影响大小
    #二分类逻辑回归的 `coef_` 是二维数组：`shape = (1, 特征数量)
    pc_names = [f"PC{i + 1}" for i in range(model.coef_.shape[1])]
    coef = pd.DataFrame({"feature": pc_names, "coef": model.coef_[0]})
    coef["abs_coef"] = coef["coef"].abs()
    coef = coef.sort_values("abs_coef", ascending=False).drop(columns="abs_coef")
    coef.to_csv(TAB_DIR / "异常二分类_特征权重系数表.csv",index=False, encoding="utf-8-sig")
    print(f"异常二分类验证集选中模型: {chosen}（PCA累计解释方差比={evr:.4f}）")
    print(f"异常二分类在验证集上按F1搜索的最优决策阈值 = {threshold:.4f}，验证集F1 = {val_f1:.4f}")
    print(f"异常二分类 test 结果: {res.iloc[0].to_dict()}")
    print("异常二分类主成分系数绝对值最大的前10:")
    print(coef.head(10).to_string(index=False))
    return res

def per_class_table(y_true, y_pred, labels, names):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"class_id": labels, "class_name": names,"precision": p.round(4), "recall": r.round(4),"f1": f.round(4), "support": s.astype(int)})

def multilabel_metrics(y_true, pred):
    return {
    #`subset_accuracy`，中文常叫**子集准确率 / 样本完全匹配准确率**，是多标签分类的指标
    #对一条样本，**只有它所有标签的预测结果和真实标签全部一模一样**，才算预测正确
        "subset_accuracy": round(accuracy_score(y_true, pred), 4),
        "hamming_loss": round(hamming_loss(y_true, pred), 4),
        "macro_f1": round(f1_score(y_true, pred, average="macro", zero_division=0), 4),
        "micro_f1": round(f1_score(y_true, pred, average="micro", zero_division=0), 4)}

def run_scene_multilabel(df, stat_cols):
    ycols = [f"class_{i}" for i in range(N_CLASSES)]
    masks = {s: (df["split"] == s).values for s in SPLITS}
    ytr = df.loc[masks["train"], ycols].values.astype(int)
    yva = df.loc[masks["valid"], ycols].values.astype(int)
    yte = df.loc[masks["test"], ycols].values.astype(int)

    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集分类模块————场景多标签分类")
    print("=" * 100)
    print(f"经统计，ROD障碍物数据集场景多标签分类任务中train(训练集)有{len(ytr)}条数据，valid(验证集)有{len(yva)}条数据， test(测试集)有{len(yte)}条数据")
    print(f"输入特征为整图HOG+HSV+LBP视觉特征，PCA降至{PCA_DIM}维")
    print(f"25类标签中，train(训练集)正例数范围为[{int(ytr.sum(axis=0).min())},{int(ytr.sum(axis=0).max())}]")

    def new_clf(n_estimators=200, max_depth=None):
        return MultiOutputClassifier(RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE))

    candidates = [
        ("RF-100", new_clf(100)),
        ("RF-200", new_clf(200)),
        ("RF-200-depth20", new_clf(200, 20)),
    ]
    rows, selections = [], []

    # 基线：仅 8 个统计特征，验证“数量/面积/位置”本身能学到多少
    Xs = df[stat_cols].values.astype(np.float32)
    clf0, chosen0, sel0 = select_by_valid(candidates, Xs[masks["train"]], ytr, Xs[masks["valid"]], yva,macro_f1, "场景多标签-统计基线")
    sel0["特征集"] = "8统计特征基线"
    selections.append(sel0)
    pred0 = clf0.predict(Xs[masks["test"]])
    #`**` 在字典里的作用是：**把另一个字典里面所有的键值对，拆开、合并进当前这个字典。
    rows.append({"任务": "场景多标签", "特征集": "8统计特征基线","验证集选中": chosen0, **multilabel_metrics(yte, pred0)})

    # 增强：整图 HOG/HSV/LBP 视觉特征，对比特征表示的作用
    Xvis = build_scene_visual_features(df)
    Xtr_v, Xva_v, Xte_v, _, evr = scale_pca_by_split(Xvis[masks["train"]], Xvis[masks["valid"]], Xvis[masks["test"]], PCA_DIM)
    #np.hstack是横向拼接，也就是**把左右两部分特征拼在一起，列变多，样本行数不变
    Xtr = np.hstack([Xs[masks["train"]], Xtr_v])
    Xva = np.hstack([Xs[masks["valid"]], Xva_v])
    Xte = np.hstack([Xs[masks["test"]], Xte_v])
    clf1, chosen1, sel1 = select_by_valid(candidates, Xtr, ytr, Xva, yva, macro_f1, "场景多标签-视觉增强")
    sel1["特征集"] = "8统计特征+整图视觉特征PCA200"
    selections.append(sel1)
    pred1 = clf1.predict(Xte)
    rows.append({"任务": "场景多标签", "特征集": "8统计特征+整图视觉特征PCA200","验证集选中": chosen1, **multilabel_metrics(yte, pred1)})

    pd.concat(selections, ignore_index=True).to_csv(TAB_DIR / "场景多标签_验证集模型选择表.csv", index=False, encoding="utf-8-sig")
    res = pd.DataFrame(rows)
    res.to_csv(TAB_DIR / "场景多标签_特征评估表.csv", index=False, encoding="utf-8-sig")
    print(f"整图视觉特征PCA累计解释方差比 = {evr:.4f}")
    print(res.to_string(index=False))

    per = per_class_table(yte, pred1, list(range(N_CLASSES)), CLASS_NAMES)
    per.to_csv(TAB_DIR / "场景多标签_各类别指标表.csv", index=False, encoding="utf-8-sig")
    print("增强后各类别指标:")
    print(per.sort_values("f1").to_string(index=False))
    return res

def subsample_by_class(part, n, rs):
    """按 class_id 分组抽样；用循环 groupby 而非 groupby.apply，跨 pandas 版本稳定。"""
    if n is None:
        return part
    chunks = []
    for _, g in part.groupby("class_id", sort=False):
        chunks.append(g if len(g) <= n else g.sample(n=n, random_state=rs))
    return pd.concat(chunks, ignore_index=True) if chunks else part

def crop_subimage(img, cx, cy, w, h, size=IMG_SIZE):
    """按归一化 YOLO 坐标裁剪标注框子图并 resize 到 size×size。"""
    H, W = img.shape[:2]
    x1 = int(max(0.0, (cx - w / 2.0) * W))
    y1 = int(max(0.0, (cy - h / 2.0) * H))
    x2 = int(min(W, (cx + w / 2.0) * W))
    y2 = int(min(H, (cy + h / 2.0) * H))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)

def build_box_visual_features(box):
    """裁剪框子图视觉特征；抽样只作用于 train，valid/test 保留全量官方分布。"""
    cache = FEAT_DIR / "box_visual_features.joblib"
    if cache.exists():
        return load(cache)

    #reset_index()就是把 DataFrame 原来的行索引，变成单独的一列，同时生成一套从 0 开始、连续的新默认行号。
    work = box.reset_index().rename(columns={"index": "row_id"})
    parts = []
    for split in SPLITS:
        part = work[work["split"] == split].copy()
        if split == "train":
            part = subsample_by_class(part, TRAIN_MAX_PER_CLASS, RANDOM_STATE)
        parts.append(part)
    sampled = pd.concat(parts, ignore_index=True)
    X_list, rows = [], []
    for r in sampled.itertuples(index=False):
        img = imread_cn(BASE_DIR / r.split / "images" / f"{r.image}.jpg")
        if img is None:
            continue
        sub = crop_subimage(img, float(r.cx), float(r.cy), float(r.w), float(r.h))
        if sub is None:
            continue
        X_list.append(extract_visual_feature(sub))
        rows.append({"split": str(r.split), "image": str(r.image),"class_id": int(r.class_id), "row_id": int(r.row_id)})
    if not X_list:
        raise ValueError("标注框视觉特征提取失败：没有可裁剪的有效子图")
    X = np.vstack(X_list).astype(np.float32)
    meta = pd.DataFrame(rows)
    dump((X, meta), cache)
    return X, meta

def _top_classes(y_true, n_classes, top_n=5):
    """按样本数取前 top_n 个类别，供 ROC / PR 两图共用。"""
    support = np.bincount(y_true, minlength=n_classes)
    return np.argsort(-support)[:top_n]


def plot_roc(y_true, proba, labels, names, filename, top_n=5):
    """OvR ROC 曲线：按当前任务的类别体系画样本最多的 top_n 类。"""
    top = _top_classes(y_true, len(labels), top_n)
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in top:
        ybin = (y_true == c).astype(int)
        fpr, tpr, _ = roc_curve(ybin, proba[:, c])
        ax.plot(fpr, tpr, lw=1.5,
                label=f"{names[c]} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("假正率 FPR")
    ax.set_ylabel("真正率 TPR")
    ax.set_title(f"{len(labels)}类分类 OvR ROC 曲线（Top-{top_n} 类别）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=150)
    plt.close()


def plot_pr(y_true, proba, labels, names, filename, top_n=5):
    """OvR PR 曲线：按当前任务的类别体系画样本最多的 top_n 类。"""
    top = _top_classes(y_true, len(labels), top_n)
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in top:
        ybin = (y_true == c).astype(int)
        prec, rec, _ = precision_recall_curve(ybin, proba[:, c])
        ax.plot(rec, prec, lw=1.5,
                label=f"{names[c]} (AP={average_precision_score(ybin, proba[:, c]):.3f})")
    ax.set_xlabel("召回率 Recall")
    ax.set_ylabel("精确率 Precision")
    ax.set_title(f"{len(labels)}类分类 OvR PR 曲线（Top-{top_n} 类别）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=150)
    plt.close()


def plot_pca_scatter(Xp_te, y_te, pca, names, filename):
    """test 集 PCA 前 2 主成分散点；names 决定按 25 类还是 7 类着色。"""
    fig, ax = plt.subplots(figsize=(9, 7))
    for c, name in enumerate(names):
        m = y_te == c
        ax.scatter(Xp_te[m, 0], Xp_te[m, 1], s=8, alpha=0.5, label=name)
    ax.set_xlabel(f"PC1（解释方差 {pca.explained_variance_ratio_[0]:.3f}）")
    ax.set_ylabel(f"PC2（解释方差 {pca.explained_variance_ratio_[1]:.3f}）")
    ax.set_title(f"test 集 PCA 前 2 主成分散点（按 {len(names)} 类着色）")
    ax.legend(fontsize=8, markerscale=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=150)
    plt.close()


def run_object_classification(box):
    geom_cols = ["cx", "cy", "w", "h", "area", "aspect"]
    X_vis, meta = build_box_visual_features(box)
    X_geo = box.loc[meta["row_id"], geom_cols].values.astype(np.float32)
    masks = {s: (meta["split"] == s).values for s in SPLITS}
    Xp_tr, Xp_va, Xp_te, pca, evr = scale_pca_by_split(X_vis[masks["train"]], X_vis[masks["valid"]], X_vis[masks["test"]], PCA_DIM)

    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集分类模块————目标级单标签分类")
    print("=" * 100)
    print(f"经统计，参与视觉特征提取的标注框共{len(meta)}条")
    print(f"train框{int(masks['train'].sum())}条（每类最多{TRAIN_MAX_PER_CLASS}），valid框{int(masks['valid'].sum())}条，test框{int(masks['test'].sum())}条（后两者为官方全量）")
    print(f"子图视觉特征 {X_vis.shape[1]} 维，PCA 降至 {PCA_DIM} 维，累计解释方差比 = {evr:.4f}")

    candidates = [
        ("RF-100", RandomForestClassifier(n_estimators=100, class_weight="balanced",n_jobs=-1, random_state=RANDOM_STATE)),
        ("RF-200", RandomForestClassifier(n_estimators=200, class_weight="balanced",n_jobs=-1, random_state=RANDOM_STATE)),
        ("RF-200-depth20", RandomForestClassifier(n_estimators=200, max_depth=20,class_weight="balanced", n_jobs=-1,random_state=RANDOM_STATE)),
    ]

    all_rows, selections = [], []
    y25 = meta["class_id"].values.astype(int)
    y7 = meta["class_id"].map(COARSE_MAP).values.astype(int)

    for y, labels, names, tag in [
        (y25, list(range(N_CLASSES)), CLASS_NAMES, "目标级25类"),
        (y7, list(range(len(COARSE_NAMES))), COARSE_NAMES, "目标级7类粗分")]:
        print("\n")
        print("=" * 100)
        print(f"ROD障碍物数据集分类模块————单标签分类({tag})")
        print("=" * 100)
        print(f"train有{int(masks['train'].sum())}条，valid有{int(masks['valid'].sum())}条， test有{int(masks['test'].sum())}条")

        rows, main_model, main_pred = [], None, None
        for feat_tag, Xtr, Xva, Xte in [
            ("6维几何特征", X_geo[masks["train"]], X_geo[masks["valid"]], X_geo[masks["test"]]),
            ("视觉特征", Xp_tr, Xp_va, Xp_te)]:
            clf, chosen, sel = select_by_valid(candidates, Xtr, y[masks["train"]], Xva, y[masks["valid"]],macro_f1, f"目标单标签({tag})-{feat_tag}")
            sel["任务"] = tag
            sel["特征集"] = feat_tag
            selections.append(sel)
            pred = clf.predict(Xte)
            rows.append({
                "任务": tag, "特征集": feat_tag, "验证集选中": chosen,
                "accuracy": round(accuracy_score(y[masks["test"]], pred), 4),
                "balanced_accuracy": round(balanced_accuracy_score(y[masks["test"]], pred), 4),
                "macro_f1": round(macro_f1(y[masks["test"]], pred), 4)})
            if feat_tag == "视觉特征":
                main_model, main_pred = clf, pred
        res = pd.DataFrame(rows)
        res.to_csv(TAB_DIR / f"单标签分类({tag})_特征评估表.csv",index=False, encoding="utf-8-sig")
        all_rows.append(res)
        print(res.to_string(index=False))

        # 视觉特征作为主方案：混淆矩阵、逐类指标、ROC 与 PR、主成分重要性、PCA 散点
        plot_confusion(y[masks["test"]], main_pred, labels, names,f"单标签分类({tag})_主方案混淆矩阵.png",f"单标签分类({tag})主方案混淆矩阵")
        per = per_class_table(y[masks["test"]], main_pred, labels, names)
        per.to_csv(TAB_DIR / f"单标签分类({tag})_各类别指标表.csv",index=False, encoding="utf-8-sig")

        # 25 类与 7 类都输出这一组解释图，文件名带各自 tag 前缀，避免互相覆盖
        proba = main_model.predict_proba(Xp_te)
        plot_roc(y[masks["test"]], proba, labels, names,f"单标签分类{tag}视觉分类_ROC曲线.png")
        plot_pr(y[masks["test"]], proba, labels, names,f"单标签分类{tag}视觉分类_PR曲线.png")
        imp = pd.Series(main_model.feature_importances_).sort_values(ascending=False).head(20)
        imp_df = pd.DataFrame({
            "主成分": [f"PC{i + 1}" for i in imp.index],
            "重要性": imp.values.round(4)})
        imp_df.to_csv(TAB_DIR / f"单标签分类{tag}视觉分类_特征重要性Top20.csv",index=False, encoding="utf-8-sig")
        plot_pca_scatter(Xp_te, y[masks["test"]], pca, names,f"单标签分类{tag}视觉分类_PCA二维散点.png")

    pd.concat(selections, ignore_index=True).to_csv(TAB_DIR / "目标级分类_验证集模型选择表.csv",index=False, encoding="utf-8-sig")
    return pd.concat(all_rows, ignore_index=True)

def plot_summary(res_all):
    tasks = [("异常二分类", "f1"), ("场景多标签", "macro_f1")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (task, metric) in zip(axes, tasks):
        sub = res_all[res_all["任务"] == task]
        if len(sub) == 0:
            continue
        sns.barplot(data=sub, x="特征集", y=metric, ax=ax, color="steelblue")
        ax.set_title(f"分类任务: {task} - {metric}")
        ax.set_ylabel(metric)
        #plt.setp批量设置文字的属性，ha="right"：水平对齐方式为右对齐，文字的右端对齐刻度线，旋转之后排版更整齐好看
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    obj = res_all[res_all["任务"].astype(str).str.startswith("目标级")]
    if len(obj) > 0:
        sns.barplot(data=obj, x="任务", y="macro_f1", hue="特征集", ax=axes[2])
        axes[2].set_title("目标级分类: 几何特征 vs 视觉特征")
        axes[2].set_ylabel("macro_f1")
        plt.setp(axes[2].get_xticklabels(), rotation=30, ha="right")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "ROD障碍物数据集分类结果对比.png", dpi=150)
    plt.close()

if __name__ == "__main__":
    print("=" * 100)
    print("ROD障碍物数据集 —— 数据分类模块")
    print("=" * 100)

    df, box, stat_cols = load_classification_tables()
    print(f"ROD障碍物数据集不同输出表合并后图像级特征表{len(df)} 行，统计特征 {df.shape[1]}个")
    print("该合并后的图像级特征表特征的字段类型为:")
    print(df.dtypes)
    print(f"ROD障碍物数据集不同输出表合并后清洗标注框{len(box)}行，统计特征{box.shape[1]} 个")
    print("该合并后清洗标注框特征的字段类型为:")
    print(box.dtypes)
    print("数据分类空间数值型特征有:")
    print(stat_cols)

    r1 = run_anomaly_binary(df)
    r2 = run_scene_multilabel(df, stat_cols)
    r3 = run_object_classification(box)
    res_all = pd.concat([r1, r2, r3], ignore_index=True, sort=False)
    res_all.to_csv(TAB_DIR / "分类结果汇总表.csv", index=False, encoding="utf-8-sig")
    plot_summary(res_all)

    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集 —— 分类结果汇总")
    print("=" * 100)
    print(res_all.to_string(index=False))
