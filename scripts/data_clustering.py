from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from skimage.feature import hog as skimage_hog
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import cdist

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "data/archive/ROD-Dataset/dataset"
TABLE_DIR = ROOT / "output/tables"
IMAGE_OUT_DIR = ROOT / "output/crops_images"
CROP_NO_PAD_OUT_DIR = ROOT / "output/cropping_without_padding"   # 无补边、无缩放的原始裁剪图
TABLE_OUT_DIR = ROOT / "output/tables"
FIGURE_OUT_DIR = ROOT / "output/figures"

SIZE = 64

'''按 YOLO 标注框裁剪目标，等比例缩放并补边，输出 64×64 图像。'''
def letterbox(image, size=SIZE):
    """等比例缩放并居中补边，保持目标原有长宽比。"""
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation) #interpolation是插值方法，代表图像缩放时的插值方式

    top = (size - new_height) // 2
    bottom = size - new_height - top
    left = (size - new_width) // 2
    right = size - new_width - left
    return cv2.copyMakeBorder(
        resized, top, bottom, left, right, borderType=cv2.BORDER_REPLICATE
    ) #top等参数是补边的宽度，borderType是补边的方式


def image_cropping():
    boxes = pd.read_csv(TABLE_DIR / "清洗后图像标注框信息表.csv")
    boxes = boxes[~boxes["clipped"]].reset_index(drop=True)  # 去除越界标注框，避免裁剪出残缺目标
    boxes = boxes.sort_values(["split", "image"], kind="stable")
    IMAGE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    count = 0
    records = []  # 收集 (输出文件名, class_id, 原图, split, index) 用于写映射表

    for (split, image), group in boxes.groupby(["split", "image"], sort=False):
        image_path = BASE_DIR / split / "images" / f"{image}.jpg"
        image_data = cv2.imdecode(
            np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image_data is None:
            continue

        height, width = image_data.shape[:2]
        for index, row in enumerate(group.itertuples(index=False), start=1):
            x1 = max(0, int((row.cx - row.w / 2) * width))
            x2 = min(width, int((row.cx + row.w / 2) * width))
            y1 = max(0, int((row.cy - row.h / 2) * height))
            y2 = min(height, int((row.cy + row.h / 2) * height))

            crop = image_data[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            name = f"{image}_{index}.jpg"
            cv2.imencode(".jpg", letterbox(crop))[1].tofile(str(IMAGE_OUT_DIR / name))
            count += 1

            # 只有成功写盘后才记录，保证映射表与 OUT_DIR 文件一一对应
            records.append({
                "crop_name": name,        # 输出文件名（主键，用于 join）
                "class_id": row.class_id, # 类别
                "split": split,
                "image": image,           # 原图名
                "index": index,           # 该框在原图中的序号
            })

    # 写映射表
    crop_table = pd.DataFrame(records, columns=["crop_name", "class_id", "split", "image", "index"])
    crop_table.to_csv(TABLE_OUT_DIR / "裁剪后图片信息表.csv", index=False, encoding="utf-8-sig")

    # print(f"已输出 {count} 张裁剪图：{IMAGE_OUT_DIR}")
    # print(f"已写出映射表：{TABLE_OUT_DIR / '裁剪后图片信息表.csv'}")


'''按 YOLO 标注框裁剪目标，不缩放、不补边，输出原始尺寸的裁剪图。'''
def image_cropping_without_padding():
    boxes = pd.read_csv(TABLE_DIR / "清洗后图像标注框信息表.csv")
    boxes = boxes[~boxes["clipped"]].reset_index(drop=True)  # 去除越界标注框
    boxes = boxes.sort_values(["split", "image"], kind="stable")
    CROP_NO_PAD_OUT_DIR.mkdir(parents=True, exist_ok=True)

    count = 0
    records = []  # 收集 (输出文件名, class_id, 原图, split, index, crop_width, crop_height) 用于写映射表

    for (split, image), group in boxes.groupby(["split", "image"], sort=False):
        image_path = BASE_DIR / split / "images" / f"{image}.jpg"
        image_data = cv2.imdecode(
            np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image_data is None:
            continue

        height, width = image_data.shape[:2]
        for index, row in enumerate(group.itertuples(index=False), start=1):
            x1 = max(0, int((row.cx - row.w / 2) * width))
            x2 = min(width, int((row.cx + row.w / 2) * width))
            y1 = max(0, int((row.cy - row.h / 2) * height))
            y2 = min(height, int((row.cy + row.h / 2) * height))
            # 裁剪框小于 16×16 直接忽略，不输出也不记录
            if (x2 - x1) < 16 or (y2 - y1) < 16:
                continue

            crop = image_data[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            name = f"{image}_{index}.jpg"
            crop_h, crop_w = crop.shape[:2]
            cv2.imencode(".jpg", crop)[1].tofile(str(CROP_NO_PAD_OUT_DIR / name))
            count += 1

            # 只有成功写盘后才记录，保证映射表与输出目录文件一一对应
            records.append({
                "crop_name": name,         # 输出文件名（主键，用于 join）
                "class_id": row.class_id,  # 类别
                "split": split,
                "image": image,            # 原图名
                "index": index,            # 该框在原图中的序号
                "crop_width": crop_w,      # 裁剪图实际宽度
                "crop_height": crop_h,     # 裁剪图实际高度
            })

    crop_table = pd.DataFrame(
        records,
        columns=["crop_name", "class_id", "split", "image", "index", "crop_width", "crop_height"],
    )
    crop_table.to_csv(TABLE_OUT_DIR / "裁剪后无缩略图片信息表.csv", index=False, encoding="utf-8-sig")

    # print(f"已输出 {count} 张无补边裁剪图：{CROP_NO_PAD_OUT_DIR}")
    # print(f"已写出映射表：{TABLE_OUT_DIR / '裁剪后无缩略图片信息表.csv'}")


"""对裁剪图批量提取 HSV 48 维直方图特征。"""

HSV_BINS = 16
CHANNEL_RANGES = [(0, 180), (0, 256), (0, 256)]        # H / S / V

def imread_unicode(path):
    """兼容 Windows 中文路径的图像读取。"""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)

def extract_one_hsv(image):
    """返回 48 维向量：H、S、V 各 16 个 bin 的像素占比，每通道和为 1。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    features = []
    for channel, value_range in enumerate(CHANNEL_RANGES):
        histogram = cv2.calcHist([hsv], [channel], None, [HSV_BINS], value_range)
        histogram = histogram.ravel().astype(np.float32)
        total = histogram.sum()
        if total > 0:
            histogram /= total
        features.append(histogram)
    return np.concatenate(features)

def extract_all_hsv():
    table = pd.read_csv(TABLE_DIR / "裁剪后无缩略图片信息表.csv", encoding="utf-8-sig")
    matrix, keep_rows = [], []
    skipped = 0

    for i, row in enumerate(table.itertuples(index=False)):
        image = imread_unicode(CROP_NO_PAD_OUT_DIR / row.crop_name)
        if image is None:
            skipped += 1
            continue
        matrix.append(extract_one_hsv(image))
        keep_rows.append(i)

    if not matrix:
        raise RuntimeError("没有任何图片成功读取，无法提取 HSV 特征")

    X = np.vstack(matrix)
    assert X.shape[1] == HSV_BINS * 3, "特征维度异常"

    table = table.iloc[keep_rows].reset_index(drop=True)
    table["hsv_feature_row"] = np.arange(len(table))

    TABLE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_DIR / "裁剪后无缩略图片信息表加上hsv特征行.csv",
                 index=False, encoding="utf-8-sig")
    np.save(TABLE_DIR / "hsv_features.npy", X)

    # print(f"特征矩阵：{X.shape}，跳过 {skipped} 张，有效 {len(table)} 行")


"""对裁剪图批量提取 HOG 1764 维形状/纹理特征。"""

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"
HOG_DIM = 1764   # 64÷8=8 个单元 → (8-1)×(8-1)=49 个块 × 2×2 单元 × 9 方向

def extract_one_hog(image):
    """返回 1764 维 HOG 向量，输入为 64×64 裁剪图。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) #转灰度
    feature = skimage_hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        feature_vector=True,
    )
    return feature.astype(np.float32)

def extract_all_hog():
    # HOG 使用独立的补边裁剪表，不依赖 HSV 的中间表
    table = pd.read_csv(TABLE_DIR / "裁剪后图片信息表.csv", encoding="utf-8-sig")
    matrix, skipped = [], 0
    hog_feature_rows = []

    for row in table.itertuples(index=False):
        image = imread_unicode(IMAGE_OUT_DIR / row.crop_name)
        if image is None:
            skipped += 1
            hog_feature_rows.append(-1)
            continue
        matrix.append(extract_one_hog(image))
        hog_feature_rows.append(len(matrix) - 1)

    X = np.vstack(matrix)
    assert X.shape[1] == HOG_DIM, "特征维度异常"

    table["hog_feature_row"] = hog_feature_rows
    table.to_csv(TABLE_DIR / "裁剪后图片信息表加上hsv和hog特征行.csv", index=False, encoding="utf-8-sig")
    np.save(TABLE_DIR / "hog_features.npy", X)

    # print(f"特征矩阵：{X.shape}，跳过 {skipped} 张")


"""全局 HSV 聚类的 k 值扫描：一次算出惯性、轮廓系数、Calinski-Harabasz 三条曲线。"""

K_MIN, K_MAX = 2, 15
SILHOUETTE_SAMPLE = 5000    # 轮廓系数全量算要 37k² 距离，抽样计算
K_SCAN_SEED = 42

def scan_k_values(k_min=K_MIN, k_max=K_MAX):
    X = np.sqrt(np.load(TABLE_DIR / "hsv_features.npy"))   # Hellinger 变换，让直方图适合欧氏距离
    rs = np.random.RandomState(K_SCAN_SEED)
    sample_idx = rs.choice(len(X), min(SILHOUETTE_SAMPLE, len(X)), replace=False)
    X_sample = X[sample_idx]

    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=K_SCAN_SEED).fit(X)
        labels_sample = model.labels_[sample_idx]
        rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(X_sample, labels_sample),
            "calinski_harabasz": calinski_harabasz_score(X, model.labels_),
        })
        # print(f"k={k:2d}  惯性={rows[-1]['inertia']:.1f}  "
        #       f"轮廓系数={rows[-1]['silhouette']:.4f}  "
        #       f"CH={rows[-1]['calinski_harabasz']:.1f}")

    result = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    metrics = [("inertia", "惯性（肘部法）"), ("silhouette", "轮廓系数"), ("calinski_harabasz", "Calinski-Harabasz")]
    for axis, (column, title) in zip(axes, metrics):
        axis.plot(result["k"], result[column], marker="o")
        axis.set_title(title)
        axis.set_xlabel("k")
        axis.set_xticks(result["k"])
        axis.grid(alpha=0.3)
    fig.tight_layout()
    FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_OUT_DIR / "全局HSV聚类K值扫描曲线.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # print(f"已写出：{FIGURE_OUT_DIR / '全局HSV聚类K值扫描曲线.png'}")
    return result


"""全局 HSV 聚类的三种算法：K-Means、层次聚类、DBSCAN。"""

K_HSV = 6                 # 由 k 值扫描的局部峰值确定
HIER_SAMPLE_SIZE = 8000   # 层次聚类按类别等比例抽样，37k 全量距离矩阵约 5.5 GB
CLUSTER_SEED = 42


def load_hsv_matrix():
    """读取 HSV 矩阵（Hellinger 变换）与逐行对应的裁剪表。"""
    X = np.sqrt(np.load(TABLE_DIR / "hsv_features.npy"))
    table = pd.read_csv(TABLE_DIR / "裁剪后无缩略图片信息表加上hsv特征行.csv", encoding="utf-8-sig")
    assert len(table) == len(X), "裁剪表行数与特征矩阵不一致"
    return X, table

def sample_index(size):
    """固定种子的抽样下标，供轮廓系数等二次计算使用,相同的种子每次产生相同的随机序列"""
    return np.random.RandomState(CLUSTER_SEED).choice(
        size, min(SILHOUETTE_SAMPLE, size), replace=False
    )

def clustering_metrics(X, labels, class_ids, idx):
    """统一计算簇数、噪声率、轮廓系数、CH、ARI、NMI。"""
    valid = labels != -1
    clusters = np.unique(labels[valid])
    result = {
        "n_clusters": int(len(clusters)),
        "noise_ratio": float((~valid).mean()),
        "silhouette": np.nan,
        "calinski_harabasz": np.nan,
        "ari": float(adjusted_rand_score(class_ids, labels)),
        "nmi": float(normalized_mutual_info_score(class_ids, labels)),
    }
    if len(clusters) >= 2:
        sub = idx[valid[idx]]
        if len(np.unique(labels[sub])) >= 2:
            result["silhouette"] = float(silhouette_score(X[sub], labels[sub]))
        if valid.sum() > len(clusters):
            result["calinski_harabasz"] = float(calinski_harabasz_score(X[valid], labels[valid]))
    return result

def save_cluster_table(table, labels, algorithm, prefix="全局HSV聚类"):
    """把聚类标签写回裁剪表，行序与特征矩阵一一对应。

    传入的 table 可以只含 crop_name 一列（HSV 侧即如此），此时输出仅
    crop_name + cluster_label，其余列按 crop_name 关联回原始裁剪表即可。
    """
    output = table.copy()
    output["cluster_label"] = labels
    path = TABLE_DIR / f"{prefix}_{algorithm}标签表.csv"
    output.to_csv(path, index=False, encoding="utf-8-sig")
    # print(f"已写出：{path}")

def cluster_hsv_kmeans(k=K_HSV):
    """全局 HSV 的 K-Means 聚类。"""
    X, table = load_hsv_matrix()
    labels = KMeans(n_clusters=k, n_init=10, random_state=CLUSTER_SEED).fit_predict(X)
    metrics = clustering_metrics(X, labels, table["class_id"].to_numpy(), sample_index(len(X)))
    metrics.update({"algorithm": "KMeans", "k": k})
    save_cluster_table(table[["crop_name"]], labels, "KMeans")
    print(f"K-Means：k={k}，轮廓系数={metrics['silhouette']:.4f}，ARI={metrics['ari']:.4f}")
    return metrics

def stratified_sample_index(class_ids, total):
    """按类别等比例抽样，避免大类占满样本。"""
    rs = np.random.RandomState(CLUSTER_SEED)
    picked = []
    for class_id in np.unique(class_ids):
        members = np.flatnonzero(class_ids == class_id)
        count = max(1, round(total * len(members) / len(class_ids)))
        picked.append(rs.choice(members, min(count, len(members)), replace=False))
    return np.concatenate(picked)

def save_dendrogram(Z, p=30, prefix="全局HSV"):
    """截断树状图：只显示最后 p 次合并，否则 8000 个叶子无法辨认。"""
    fig, axis = plt.subplots(figsize=(12, 5))
    dendrogram(Z, truncate_mode="lastp", p=p, show_contracted=True,
               leaf_font_size=8, ax=axis)
    axis.set_ylabel("Ward 合并距离")
    axis.set_title(f"{prefix} 层次聚类树状图（截断显示最后 30 次合并）")
    fig.tight_layout()
    FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_OUT_DIR / f"{prefix}层次聚类树状图.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

def cluster_hsv_hierarchical(k=K_HSV, sample_size=HIER_SAMPLE_SIZE):
    """全局 HSV 的层次聚类：分层抽样建 Ward 树，再按簇中心分配全量样本。"""
    X, table = load_hsv_matrix()
    class_ids = table["class_id"].to_numpy()
    sub_idx = stratified_sample_index(class_ids, sample_size)

    Z = linkage(X[sub_idx], method="ward")
    labels_sub = fcluster(Z, t=k, criterion="maxclust")
    clusters = np.unique(labels_sub)
    centers = np.vstack([X[sub_idx][labels_sub == c].mean(axis=0) for c in clusters])
    labels = cdist(X, centers).argmin(axis=1)

    metrics = clustering_metrics(X, labels, class_ids, sample_index(len(X)))
    metrics.update({"algorithm": "层次聚类", "k": k})
    save_cluster_table(table[["crop_name"]], labels, "层次聚类")
    save_dendrogram(Z)
    print(f"层次聚类：k={k}（抽样 {len(sub_idx)} 条），轮廓系数={metrics['silhouette']:.4f}，ARI={metrics['ari']:.4f}")
    return metrics

def cluster_hsv_dbscan(eps=None, min_samples=10):
    """全局 HSV 的 DBSCAN；eps 未指定时用 k-距离的 90% 分位自动估计。"""
    X, table = load_hsv_matrix()
    if eps is None:
        probe = X[sample_index(len(X))]
        distances = NearestNeighbors(n_neighbors=min_samples).fit(probe).kneighbors(probe)[0]
        eps = float(np.percentile(distances[:, -1], 90))
    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X)
    metrics = clustering_metrics(X, labels, table["class_id"].to_numpy(), sample_index(len(X)))
    metrics.update({"algorithm": "DBSCAN", "k": metrics["n_clusters"], "eps": round(eps, 4)})
    save_cluster_table(table[["crop_name"]], labels, "DBSCAN")
    # print(f"DBSCAN：eps={eps:.4f}，簇数={metrics['n_clusters']}，"
    #       f"噪声率={metrics['noise_ratio']:.2%}，ARI={metrics['ari']:.4f}")
    return metrics

def compare_hsv_clustering(k=K_HSV):
    """依次运行三种算法，汇总对比表并画出指标对比图。"""
    rows = [cluster_hsv_kmeans(k), cluster_hsv_hierarchical(k), cluster_hsv_dbscan()]
    summary = pd.DataFrame(rows)[
        ["algorithm", "k", "n_clusters", "noise_ratio", "silhouette", "calinski_harabasz", "ari", "nmi"]
    ]
    summary.to_csv(TABLE_DIR / "全局HSV聚类算法对比表.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))

    metric_columns = ["silhouette", "ari", "nmi"]
    metric_labels = ["轮廓系数", "ARI", "NMI"]
    positions = np.arange(len(metric_columns))
    width = 0.25
    fig, axis = plt.subplots(figsize=(8, 4))
    for i, row in summary.iterrows():
        axis.bar(positions + (i - 1) * width,
                 [row[column] for column in metric_columns], width, label=row["algorithm"])
    axis.set_xticks(positions)
    axis.set_xticklabels(metric_labels)
    axis.set_title("全局 HSV 三种聚类算法指标对比")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_OUT_DIR / "全局HSV聚类算法对比.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"已写出：{TABLE_DIR / '全局HSV聚类算法对比表.csv'}")
    print(f"已写出：{FIGURE_OUT_DIR / '全局HSV聚类算法对比.png'}")
    return summary


"""全局 HOG 聚类：先标准化 + PCA 降维，再跑三种算法。"""

HOG_PCA_DIM = 100    # 累计解释方差约 68.9%，1764 维直接聚类会被冗余维主导
K_HOG = 3            # 由轮廓系数峰值确定：k=3 时 0.187，k=6 时仅 0.121

def load_hog_matrix():
    """读取 HOG 特征，标准化后 PCA 降到 100 维。"""
    raw = np.load(TABLE_DIR / "hog_features.npy")
    table = pd.read_csv(TABLE_DIR / "裁剪后图片信息表加上hsv和hog特征行.csv", encoding="utf-8-sig")
    assert len(table) == len(raw), "裁剪表行数与特征矩阵不一致"
    scaled = StandardScaler().fit_transform(raw)
    pca = PCA(n_components=HOG_PCA_DIM, svd_solver="randomized", random_state=CLUSTER_SEED)
    X = pca.fit_transform(scaled)
    print(f"HOG 降维：{raw.shape} → {X.shape}，累计解释方差 {pca.explained_variance_ratio_.sum():.2%}")
    return X, table

def load_class_hog_matrix(class_id):
    """从全量 HOG（PCA 100 维）空间中取指定类别的子集，保持全局降维口径一致。"""
    X, table = load_hog_matrix()
    mask = (table["class_id"] == class_id).to_numpy()
    subset_table = table.loc[mask].reset_index(drop=True)
    print(f"类别 {class_id}：抽取 {len(subset_table)} 条，特征 {X[mask].shape}")
    return X[mask], subset_table

def scan_hog_k_values(k_min=K_MIN, k_max=K_MAX, class_id=None, prefix="全局HOG聚类"):
    """HOG 空间的 k 值扫描：三指标曲线，只出图不落表；class_id 不为空时做类内扫描。"""
    if class_id is None:
        X, _ = load_hog_matrix()
    else:
        X, _ = load_class_hog_matrix(class_id)
    sample_idx = sample_index(len(X))
    X_sample = X[sample_idx]

    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=CLUSTER_SEED).fit(X)
        rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(X_sample, model.labels_[sample_idx]),
            "calinski_harabasz": calinski_harabasz_score(X, model.labels_),
        })
        print(f"k={k:2d}  惯性={rows[-1]['inertia']:.1f}  "
              f"轮廓系数={rows[-1]['silhouette']:.4f}  "
              f"CH={rows[-1]['calinski_harabasz']:.1f}")

    result = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    metrics = [("inertia", "惯性（肘部法）"), ("silhouette", "轮廓系数"), ("calinski_harabasz", "Calinski-Harabasz")]
    for axis, (column, title) in zip(axes, metrics):
        axis.plot(result["k"], result[column], marker="o")
        axis.set_title(title)
        axis.set_xlabel("k")
        axis.set_xticks(result["k"])
        axis.grid(alpha=0.3)
    fig.tight_layout()
    FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_OUT_DIR / f"{prefix}K值扫描曲线.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return result

def cluster_hog_kmeans(k=K_HOG):
    """全局 HOG 的 K-Means 聚类（100 维 PCA 空间）。"""
    X, table = load_hog_matrix()
    labels = KMeans(n_clusters=k, n_init=10, random_state=CLUSTER_SEED).fit_predict(X)
    metrics = clustering_metrics(X, labels, table["class_id"].to_numpy(), sample_index(len(X)))
    metrics.update({"algorithm": "KMeans", "k": k})
    save_cluster_table(table, labels, "KMeans", prefix="全局HOG聚类")
    print(f"K-Means：k={k}，轮廓系数={metrics['silhouette']:.4f}，ARI={metrics['ari']:.4f}")
    return metrics

def cluster_hog_hierarchical(k=K_HOG, sample_size=HIER_SAMPLE_SIZE):
    """全局 HOG 的层次聚类：分层抽样建 Ward 树，再按簇中心分配全量样本。"""
    X, table = load_hog_matrix()
    class_ids = table["class_id"].to_numpy()
    sub_idx = stratified_sample_index(class_ids, sample_size)

    Z = linkage(X[sub_idx], method="ward")
    labels_sub = fcluster(Z, t=k, criterion="maxclust")
    clusters = np.unique(labels_sub)
    centers = np.vstack([X[sub_idx][labels_sub == c].mean(axis=0) for c in clusters])
    labels = cdist(X, centers).argmin(axis=1)

    metrics = clustering_metrics(X, labels, class_ids, sample_index(len(X)))
    metrics.update({"algorithm": "层次聚类", "k": k})
    save_cluster_table(table, labels, "层次聚类", prefix="全局HOG聚类")
    save_dendrogram(Z, prefix="全局HOG")
    print(f"层次聚类：k={k}（抽样 {len(sub_idx)} 条），轮廓系数={metrics['silhouette']:.4f}，ARI={metrics['ari']:.4f}")
    return metrics

def cluster_hog_dbscan(eps=None, min_samples=10):
    """全局 HOG 的 DBSCAN；eps 未指定时用 k-距离的 90% 分位自动估计。"""
    X, table = load_hog_matrix()
    if eps is None:
        probe = X[sample_index(len(X))]
        distances = NearestNeighbors(n_neighbors=min_samples).fit(probe).kneighbors(probe)[0]
        eps = float(np.percentile(distances[:, -1], 90))
    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X)
    metrics = clustering_metrics(X, labels, table["class_id"].to_numpy(), sample_index(len(X)))
    metrics.update({"algorithm": "DBSCAN", "k": metrics["n_clusters"], "eps": round(eps, 4)})
    save_cluster_table(table, labels, "DBSCAN", prefix="全局HOG聚类")
    print(f"DBSCAN：eps={eps:.4f}，簇数={metrics['n_clusters']}，"
          f"噪声率={metrics['noise_ratio']:.2%}，ARI={metrics['ari']:.4f}")
    return metrics

def compare_hog_clustering(k=K_HOG):
    """依次运行三种算法，汇总对比表并画出指标对比图。"""
    rows = [cluster_hog_kmeans(k), cluster_hog_hierarchical(k), cluster_hog_dbscan()]
    summary = pd.DataFrame(rows)[
        ["algorithm", "k", "n_clusters", "noise_ratio", "silhouette", "calinski_harabasz", "ari", "nmi"]
    ]
    summary.to_csv(TABLE_DIR / "全局HOG聚类算法对比表.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))

    metric_columns = ["silhouette", "ari", "nmi"]
    metric_labels = ["轮廓系数", "ARI", "NMI"]
    positions = np.arange(len(metric_columns))
    width = 0.25
    fig, axis = plt.subplots(figsize=(8, 4))
    for i, row in summary.iterrows():
        axis.bar(positions + (i - 1) * width,
                 [row[column] for column in metric_columns], width, label=row["algorithm"])
    axis.set_xticks(positions)
    axis.set_xticklabels(metric_labels)
    axis.set_title("全局 HOG 三种聚类算法指标对比")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_OUT_DIR / "全局HOG聚类算法对比.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"已写出：{TABLE_DIR / '全局HOG聚类算法对比表.csv'}")
    print(f"已写出：{FIGURE_OUT_DIR / '全局HOG聚类算法对比.png'}")
    return summary


"""样本量最大的 Person 类（8501 条）类内 HOG 聚类：k 扫描 + 三种算法对比。"""

PERSON_CLASS_ID = 3
K_PERSON_HOG = 3   # 类内扫描：k=3 时轮廓 0.215 且惯性降幅最陡，k≥5 轮廓骤降

def person_metrics(X, labels):
    """类内聚类指标：轮廓系数、CH、噪声率、簇大小；类内只有一类，ARI/NMI 无意义。"""
    valid = labels != -1
    clusters = np.unique(labels[valid])
    result = {
        "n_clusters": int(len(clusters)),
        "noise_ratio": float((~valid).mean()),
        "silhouette": np.nan,
        "calinski_harabasz": np.nan,
    }
    if len(clusters) >= 2:
        idx = sample_index(len(X))
        sub = idx[valid[idx]]
        if len(np.unique(labels[sub])) >= 2:
            result["silhouette"] = float(silhouette_score(X[sub], labels[sub]))
        if valid.sum() > len(clusters):
            result["calinski_harabasz"] = float(calinski_harabasz_score(X[valid], labels[valid]))
    sizes = pd.Series(labels).value_counts().sort_index()
    result["cluster_sizes"] = " / ".join(f"{c}:{n}" for c, n in sizes.items())
    return result

def cluster_person_hog_kmeans(k=K_PERSON_HOG):
    """Person 类内的 K-Means 聚类。"""
    X, table = load_class_hog_matrix(PERSON_CLASS_ID)
    labels = KMeans(n_clusters=k, n_init=10, random_state=CLUSTER_SEED).fit_predict(X)
    metrics = person_metrics(X, labels)
    metrics.update({"algorithm": "KMeans", "k": k})
    save_cluster_table(table, labels, "KMeans", prefix="Person类内HOG聚类")
    print(f"K-Means：k={k}，轮廓系数={metrics['silhouette']:.4f}，簇大小={metrics['cluster_sizes']}")
    return metrics

def cluster_person_hog_hierarchical(k=K_PERSON_HOG, sample_size=HIER_SAMPLE_SIZE):
    """Person 类内的层次聚类：抽样建 Ward 树，再按簇中心分配全部类内样本。"""
    X, table = load_class_hog_matrix(PERSON_CLASS_ID)
    class_ids = table["class_id"].to_numpy()
    sub_idx = stratified_sample_index(class_ids, min(sample_size, len(X)))

    Z = linkage(X[sub_idx], method="ward")
    labels_sub = fcluster(Z, t=k, criterion="maxclust")
    clusters = np.unique(labels_sub)
    centers = np.vstack([X[sub_idx][labels_sub == c].mean(axis=0) for c in clusters])
    labels = cdist(X, centers).argmin(axis=1)

    metrics = person_metrics(X, labels)
    metrics.update({"algorithm": "层次聚类", "k": k})
    save_cluster_table(table, labels, "层次聚类", prefix="Person类内HOG聚类")
    save_dendrogram(Z, prefix="Person类内HOG")
    print(f"层次聚类：k={k}（抽样 {len(sub_idx)} 条），轮廓系数={metrics['silhouette']:.4f}，簇大小={metrics['cluster_sizes']}")
    return metrics

def cluster_person_hog_dbscan(eps=None, min_samples=10):
    """Person 类内的 DBSCAN；eps 未指定时用 k-距离的 90% 分位自动估计。"""
    X, table = load_class_hog_matrix(PERSON_CLASS_ID)
    if eps is None:
        probe = X[sample_index(len(X))]
        distances = NearestNeighbors(n_neighbors=min_samples).fit(probe).kneighbors(probe)[0]
        eps = float(np.percentile(distances[:, -1], 90))
    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X)
    metrics = person_metrics(X, labels)
    metrics.update({"algorithm": "DBSCAN", "k": metrics["n_clusters"], "eps": round(eps, 4)})
    save_cluster_table(table, labels, "DBSCAN", prefix="Person类内HOG聚类")
    print(f"DBSCAN：eps={eps:.4f}，簇数={metrics['n_clusters']}，"
          f"噪声率={metrics['noise_ratio']:.2%}，簇大小={metrics['cluster_sizes']}")
    return metrics

def compare_person_hog_clustering(k=K_PERSON_HOG):
    """Person 类内三种算法对比：指标表 + 两两 ARI + 对比图。"""
    rows = [cluster_person_hog_kmeans(k), cluster_person_hog_hierarchical(k), cluster_person_hog_dbscan()]
    summary = pd.DataFrame(rows)[
        ["algorithm", "k", "n_clusters", "noise_ratio", "silhouette", "calinski_harabasz", "cluster_sizes"]
    ]
    summary.to_csv(TABLE_DIR / "Person类内HOG聚类算法对比表.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))

    labels = {
        name: pd.read_csv(TABLE_DIR / f"Person类内HOG聚类_{name}标签表.csv", encoding="utf-8-sig")["cluster_label"].to_numpy()
        for name in ["KMeans", "层次聚类", "DBSCAN"]
    }
    names = list(labels)
    print("算法两两 ARI：")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            print(f"  {names[i]} vs {names[j]}：{adjusted_rand_score(labels[names[i]], labels[names[j]]):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, column, title in zip(axes, ["silhouette", "calinski_harabasz"], ["轮廓系数", "Calinski-Harabasz"]):
        bars = axis.bar(summary["algorithm"], summary[column])
        axis.bar_label(bars, fmt="%.3g", fontsize=8)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.3)
    fig.suptitle("Person 类内 HOG 三种聚类算法指标对比")
    fig.tight_layout()
    FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_OUT_DIR / "Person类内HOG聚类算法对比.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"已写出：{TABLE_DIR / 'Person类内HOG聚类算法对比表.csv'}")
    print(f"已写出：{FIGURE_OUT_DIR / 'Person类内HOG聚类算法对比.png'}")
    return summary


def _build_image_grid(images, cols=5, cell=64, gap=4, fill=(255, 255, 255)):
    """把一组 BGR 图像拼成 cols 列的网格，不足处用白色填充。"""
    n = len(images)
    rows = int(np.ceil(n / cols))
    height = rows * cell + max(0, rows - 1) * gap
    width = cols * cell + max(0, cols - 1) * gap
    canvas = np.full((height, width, 3), fill, dtype=np.uint8)
    for index, image in enumerate(images):
        rr, cc = divmod(index, cols)
        y = rr * (cell + gap)
        x = cc * (cell + gap)
        canvas[y:y + cell, x:x + cell] = image
    return canvas

def save_person_cluster_montage(algorithm="KMeans", per_cluster=25, cols=5,
                                seed=42, prefix="Person类内HOG聚类", separate=False):
    """从 Person 类内 HOG 每个簇随机抽 25 张，拼成 5x5 网格。

    separate=False：3 个簇纵向排在同一张图里便于横向对比；
    separate=True ：每个簇单独输出一张大图（簇X样本拼图.png）。
    """
    table = pd.read_csv(TABLE_DIR / f"{prefix}_{algorithm}标签表.csv", encoding="utf-8-sig")
    clusters = sorted(table["cluster_label"].unique())
    rs = np.random.RandomState(seed)

    panels = []
    captions = []
    for cluster in clusters:
        members = table[table["cluster_label"] == cluster]
        picked = members.sample(n=min(per_cluster, len(members)), random_state=rs)
        images = []
        for crop_name in picked["crop_name"]:
            image = imread_unicode(IMAGE_OUT_DIR / crop_name)
            images.append(image if image is not None else np.full((64, 64, 3), 220, dtype=np.uint8))
        while len(images) < per_cluster:   # 簇样本不足时用白图补齐 5x5
            images.append(np.full((64, 64, 3), 255, dtype=np.uint8))
        panels.append(_build_image_grid(images, cols=cols))
        captions.append(f"簇 {cluster}（共 {len(members)} 条，抽样 {per_cluster} 张）")

    FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if separate:
        for cluster, panel, caption in zip(clusters, panels, captions):
            fig, axis = plt.subplots(figsize=(8, 8.5))
            axis.imshow(panel[:, :, ::-1])   # BGR → RGB
            axis.set_title(caption, fontsize=14)
            axis.axis("off")
            fig.tight_layout()
            out = FIGURE_OUT_DIR / f"{prefix}_{algorithm}_簇{cluster}样本拼图.png"
            fig.savefig(out, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"已写出：{out}")
        return

    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, 8.5))
    if len(panels) == 1:
        axes = [axes]
    for axis, panel, caption in zip(axes, panels, captions):
        axis.imshow(panel[:, :, ::-1])   # BGR → RGB
        axis.set_title(caption)
        axis.axis("off")
    fig.suptitle(f"{prefix} {algorithm}：各簇样本对比（5×5 网格）")
    fig.tight_layout()
    out = FIGURE_OUT_DIR / f"{prefix}_{algorithm}_簇样本拼图.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"已写出：{out}")


"""全局位置聚类：以标注框中心 (cx, cy) 为特征的 k 值扫描与三种算法。"""

POSITION_FEATURES = ["cx", "cy"]
K_POSITION = 6   # 由位置 k 值扫描确定

def load_position_matrix():
    """读取未越界框的中心坐标，按裁剪表顺序对齐，保证与外观特征行一一对应。"""
    boxes = pd.read_csv(TABLE_DIR / "清洗后图像标注框信息表.csv", encoding="utf-8-sig")
    boxes = boxes[~boxes["clipped"]].reset_index(drop=True)
    boxes = boxes.sort_values(["split", "image"], kind="stable")

    records = []
    for (split, image), group in boxes.groupby(["split", "image"], sort=False):
        for index, row in enumerate(group.itertuples(index=False), start=1):
            records.append({"crop_name": f"{image}_{index}.jpg", "cx": row.cx, "cy": row.cy})

    crops = pd.read_csv(TABLE_DIR / "裁剪后图片信息表.csv", encoding="utf-8-sig")
    position = pd.DataFrame(records).set_index("crop_name").loc[crops["crop_name"]].reset_index()
    assert position[["cx", "cy"]].notna().all().all(), "存在未能对齐的标注框"

    table = crops.merge(position, on="crop_name", how="left")
    X = table[POSITION_FEATURES].to_numpy(dtype=np.float32)
    print(f"位置特征：{X.shape}（cx / cy 归一化到 [0,1]，无需标准化与降维）")
    return X, table

def scan_position_k_values(k_min=K_MIN, k_max=K_MAX):
    """位置特征的 k 值扫描：三指标曲线，只出图不落表。"""
    X, _ = load_position_matrix()
    sample_idx = sample_index(len(X))
    X_sample = X[sample_idx]

    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=CLUSTER_SEED).fit(X)
        rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(X_sample, model.labels_[sample_idx]),
            "calinski_harabasz": calinski_harabasz_score(X, model.labels_),
        })
        print(f"k={k:2d}  惯性={rows[-1]['inertia']:.4f}  "
              f"轮廓系数={rows[-1]['silhouette']:.4f}  "
              f"CH={rows[-1]['calinski_harabasz']:.1f}")

    result = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    metrics = [("inertia", "惯性（肘部法）"), ("silhouette", "轮廓系数"), ("calinski_harabasz", "Calinski-Harabasz")]
    for axis, (column, title) in zip(axes, metrics):
        axis.plot(result["k"], result[column], marker="o")
        axis.set_title(title)
        axis.set_xlabel("k")
        axis.set_xticks(result["k"])
        axis.grid(alpha=0.3)
    fig.tight_layout()
    FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_OUT_DIR / "全局位置聚类K值扫描曲线.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return result


def cluster_size_text(labels):
    """把各簇样本数拼成一行文字，便于打印比较。"""
    sizes = pd.Series(labels).value_counts().sort_index()
    return " / ".join(f"{c}:{n}" for c, n in sizes.items())

def cluster_position_kmeans(k=K_POSITION):
    """全局位置聚类的 K-Means 实现。"""
    X, table = load_position_matrix()
    labels = KMeans(n_clusters=k, n_init=10, random_state=CLUSTER_SEED).fit_predict(X)
    metrics = clustering_metrics(X, labels, table["class_id"].to_numpy(), sample_index(len(X)))
    metrics.update({"algorithm": "KMeans", "k": k, "cluster_sizes": cluster_size_text(labels)})
    save_cluster_table(table, labels, "KMeans", prefix="全局位置聚类")
    print(f"K-Means：k={k}，轮廓系数={metrics['silhouette']:.4f}，簇大小={metrics['cluster_sizes']}")
    return metrics

def cluster_position_hierarchical(k=K_POSITION, sample_size=HIER_SAMPLE_SIZE):
    """位置聚类的层次聚类：抽样建 Ward 树，再按簇中心分配全量样本。"""
    X, table = load_position_matrix()
    class_ids = table["class_id"].to_numpy()
    sub_idx = stratified_sample_index(class_ids, min(sample_size, len(X)))

    Z = linkage(X[sub_idx], method="ward")
    labels_sub = fcluster(Z, t=k, criterion="maxclust")
    clusters = np.unique(labels_sub)
    centers = np.vstack([X[sub_idx][labels_sub == c].mean(axis=0) for c in clusters])
    labels = cdist(X, centers).argmin(axis=1)

    metrics = clustering_metrics(X, labels, class_ids, sample_index(len(X)))
    metrics.update({"algorithm": "层次聚类", "k": k, "cluster_sizes": cluster_size_text(labels)})
    save_cluster_table(table, labels, "层次聚类", prefix="全局位置聚类")
    save_dendrogram(Z, prefix="全局位置聚类")
    print(f"层次聚类：k={k}（抽样 {len(sub_idx)} 条），轮廓系数={metrics['silhouette']:.4f}，簇大小={metrics['cluster_sizes']}")
    return metrics

def cluster_position_dbscan(eps=None, min_samples=10):
    """位置聚类的 DBSCAN；二维空间用 k-距离的 90% 分位自动估计 eps。"""
    X, table = load_position_matrix()
    if eps is None:
        probe = X[sample_index(len(X))]
        distances = NearestNeighbors(n_neighbors=min_samples).fit(probe).kneighbors(probe)[0]
        eps = float(np.percentile(distances[:, -1], 90))
    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X)
    metrics = clustering_metrics(X, labels, table["class_id"].to_numpy(), sample_index(len(X)))
    metrics.update({
        "algorithm": "DBSCAN",
        "k": metrics["n_clusters"],
        "eps": round(eps, 4),
        "cluster_sizes": cluster_size_text(labels),
    })
    save_cluster_table(table, labels, "DBSCAN", prefix="全局位置聚类")
    print(f"DBSCAN：eps={eps:.4f}，簇数={metrics['n_clusters']}，"
          f"噪声率={metrics['noise_ratio']:.2%}，簇大小={metrics['cluster_sizes']}")
    return metrics

def compare_position_clustering(k=K_POSITION):
    """位置聚类三种算法对比：指标表 + 对比图。"""
    rows = [cluster_position_kmeans(k), cluster_position_hierarchical(k), cluster_position_dbscan()]
    summary = pd.DataFrame(rows)[
        ["algorithm", "k", "n_clusters", "noise_ratio", "silhouette", "calinski_harabasz",
         "ari", "nmi", "cluster_sizes"]
    ]
    summary.to_csv(TABLE_DIR / "全局位置聚类算法对比表.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))

    metric_columns = ["silhouette", "ari", "nmi"]
    metric_labels = ["轮廓系数", "ARI", "NMI"]
    positions = np.arange(len(metric_columns))
    width = 0.25
    fig, axis = plt.subplots(figsize=(8, 4))
    for i, row in summary.iterrows():
        axis.bar(positions + (i - 1) * width,
                 [row[column] for column in metric_columns], width, label=row["algorithm"])
    axis.set_xticks(positions)
    axis.set_xticklabels(metric_labels)
    axis.set_title("全局位置聚类三种算法指标对比")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_OUT_DIR / "全局位置聚类算法对比.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"已写出：{TABLE_DIR / '全局位置聚类算法对比表.csv'}")
    print(f"已写出：{FIGURE_OUT_DIR / '全局位置聚类算法对比.png'}")
    return summary

def save_position_figures(algorithm, prefix="全局位置聚类"):
    """位置聚类结果图：cx-cy 散点（纵轴翻转）"""
    table = pd.read_csv(TABLE_DIR / f"{prefix}_{algorithm}标签表.csv", encoding="utf-8-sig")
    labels = table["cluster_label"].to_numpy()
    X = table[POSITION_FEATURES].to_numpy(dtype=np.float32)
    FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 位置散点：抽样 8000 点，簇中心标注编号
    idx = np.random.RandomState(CLUSTER_SEED).choice(len(X), min(8000, len(X)), replace=False)
    fig, axis = plt.subplots(figsize=(7, 6))
    for cluster in np.unique(labels):
        mask = labels[idx] == cluster
        axis.scatter(
            X[idx][mask, 0], X[idx][mask, 1], s=4, alpha=0.5,
            color="lightgray" if cluster == -1 else None,
            label="噪声" if cluster == -1 else f"簇 {cluster}",
        )
    for cluster in np.unique(labels[labels != -1]):
        center = X[labels == cluster].mean(axis=0)
        axis.annotate(f"簇{cluster}", center, fontsize=8, ha="center",
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, ec="none"))
    axis.invert_yaxis()
    axis.set_xlabel("cx（相对横坐标）")
    axis.set_ylabel("cy（相对纵坐标，已翻转：上方为图像上方）")
    axis.set_title(f"{prefix} {algorithm}：目标中心位置分布（抽样 8000 条）")
    axis.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_OUT_DIR / f"{prefix}_{algorithm}_位置散点图.png", dpi=160, bbox_inches="tight")
    plt.close(fig)



def save_cluster_result_figures(algorithm, prefix="全局HSV聚类", feature="HSV", class_id=None):
    """按算法读取标签表，输出簇大小分布与 PCA 二维散点两张图。"""
    table = pd.read_csv(TABLE_DIR / f"{prefix}_{algorithm}标签表.csv", encoding="utf-8-sig")
    labels = table["cluster_label"].to_numpy()
    if feature == "HSV":
        X = np.sqrt(np.load(TABLE_DIR / "hsv_features.npy"))
    else:
        X = load_hog_matrix()[0]
    if class_id is not None:
        source = pd.read_csv(TABLE_DIR / "裁剪后图片信息表加上hsv和hog特征行.csv", encoding="utf-8-sig")
        X = X[(source["class_id"] == class_id).to_numpy()]
    FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) 簇大小分布
    sizes = pd.Series(labels).value_counts().sort_index()
    fig, axis = plt.subplots(figsize=(7, 4))
    bars = axis.bar(sizes.index.astype(str), sizes.values)
    axis.bar_label(bars, fontsize=8)
    axis.set_title(f"{prefix} {algorithm}：簇大小分布")
    axis.set_xlabel("簇编号（-1 为噪声）")
    axis.set_ylabel("样本数")
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURE_OUT_DIR / f"{prefix}_{algorithm}_簇大小分布.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2) PCA 二维散点图，仅抽样 8000 点保证可读性
    pca = PCA(n_components=2, random_state=CLUSTER_SEED)
    reduced = pca.fit_transform(X)
    idx = np.random.RandomState(CLUSTER_SEED).choice(len(X), min(8000, len(X)), replace=False)
    fig, axis = plt.subplots(figsize=(8, 6))
    for cluster in np.unique(labels):
        mask = labels[idx] == cluster
        axis.scatter(
            reduced[idx][mask, 0], reduced[idx][mask, 1],
            s=4, alpha=0.6, color="lightgray" if cluster == -1 else None,
            label="噪声" if cluster == -1 else f"簇 {cluster}",
        )
    axis.set_xlabel(f"PC1（解释方差 {pca.explained_variance_ratio_[0]:.1%}）")
    axis.set_ylabel(f"PC2（解释方差 {pca.explained_variance_ratio_[1]:.1%}）")
    axis.set_title(f"{prefix} {algorithm}：PCA 二维散点（抽样 8000 条）")
    axis.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_OUT_DIR / f"{prefix}_{algorithm}_PCA散点图.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"已写出 {algorithm} 的两张结果图：{FIGURE_OUT_DIR}")


if __name__ == "__main__":
    #图片提取
    # image_cropping() # 裁剪目标并保存，已完成
    # image_cropping_without_padding() # 提取无补边、无缩放的原始裁剪图

    #特征提取
    # extract_all_hsv() # 提取 HSV 特征，已完成
    # extract_all_hog() # 提取 HOG 特征

    #特征聚类
    #1、HSV 聚类
    # scan_k_values() # 全局 HSV 聚类的 k 值扫描
    # compare_hsv_clustering() # 全局 HSV 的三种聚类算法
    # for name in ["KMeans", "层次聚类", "DBSCAN"]:
    #     save_cluster_result_figures(name)

    #2、HOG整体 聚类
    # compare_hog_clustering() # 全局 HOG（标准化 + PCA100）的三种聚类算法
    # scan_hog_k_values() # 全局 HOG 的 k 值扫描曲线
    # for name in ["KMeans", "层次聚类", "DBSCAN"]:
    #     save_cluster_result_figures(name, prefix="全局HOG聚类", feature="HOG")

    #3、HOG Person 聚类
    # scan_hog_k_values(class_id=PERSON_CLASS_ID, prefix="Person类内HOG聚类") # Person 类内 k 值扫描
    # compare_person_hog_clustering() # Person 类内三种聚类算法对比
    # for name in ["KMeans", "层次聚类", "DBSCAN"]:
    #     save_cluster_result_figures(name, prefix="Person类内HOG聚类", feature="HOG", class_id=PERSON_CLASS_ID)

    #4、位置聚类
    scan_position_k_values() # 全局位置聚类的 k 值扫描
    compare_position_clustering() # 全局位置聚类的三种算法
    for name in ["KMeans", "层次聚类", "DBSCAN"]: save_position_figures(name) # 位置散点与密度热图



