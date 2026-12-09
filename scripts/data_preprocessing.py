import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
from scipy.stats import chi2_contingency
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(r"D:/NCU/数据挖掘/期末大作业/CourseProjectforDataMining/data/archive/ROD-Dataset/dataset")
OUT_DIR  = Path(r"D:/NCU/数据挖掘/期末大作业/CourseProjectforDataMining/output")
FIG_DIR, TAB_DIR, SUM_DIR = OUT_DIR / "figures", OUT_DIR / "tables", OUT_DIR / "summary"
for _d in (FIG_DIR, TAB_DIR, SUM_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "valid", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}

# sns.set_style("whitegrid")
# plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
# plt.rcParams["axes.unicode_minus"] = False

MIN_BOX_AREA = 1e-3      # 归一化面积 w*h 低于该值记为极小框（小目标）
MAX_ASPECT   = 20.0      # 宽高比超过该值记为极端长宽比
EDGE_EPS     = 1e-6      # 越界判定容差，避免把舍入误差当真实越界
MIN_EXPECTED = 5.0       # 2x2 卡方检验期望频数下限
TAIL_MERGE   = 300       # 标注数低于该值进入“合并候选 / 仅报告”
TAIL_WEIGHT  = 1000      # 标注数低于该值需要过采样或类别权重
# DUP_HAMMING  = 0         # dHash 汉明距离阈值，0 表示 64 位完全相同
N_CLASSES    = 25

#检查每个划分里的每个Image文件是否有对应的label文件
def build_pairing_table():
    rows=[]
    for split in SPLITS:
        img_dir,label_dir=BASE_DIR/split/"images",BASE_DIR/split/"labels"
        images={p.stem:p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
        labels={p.stem:p for p in label_dir.iterdir() if p.suffix.lower()==".txt"}
        for stem in sorted(set(images)|set(labels)):
            image_path,label_path=images.get(stem),labels.get(stem)
            if image_path is None:
                status="missing_image"
            elif label_path is None:
                status="missing_label"
            elif label_path.stat().st_size == 0:
                status="empty_label"
            else:
                status="ok"
            rows.append({
                "split":split,
                "image":stem,
                "has_image":image_path is not None,
                "has_label":label_path is not None,
                "label_bytes":label_path.stat().st_size if label_path is not None else 0,
                "status":status
            })
    images_labels_pair_df=pd.DataFrame(rows)
    # images_labels_pair_df.to_csv(TAB_DIR/"图像_标注配对信息表.csv", index=False, encoding="utf-8-sig")

    return images_labels_pair_df

def clean_label_box(labels_box_information,n_classes=N_CLASSES):
    label_box_df=labels_box_information.copy().reset_index(drop=True)

    need=['class_id','cx','cy','w','h']
    for col in need:
        label_box_df[col]=pd.to_numeric(label_box_df[col],errors="coerce")

    w_start,h_start=label_box_df['w'].copy(),label_box_df['h'].copy()
    nan_mask=label_box_df[need].isna().any(axis=1)
    class_mask=~label_box_df['class_id'].between(0,n_classes-1)
    start_length_mask=(w_start<=0)|(h_start<=0)

    x1,x2=label_box_df['cx']-label_box_df['w']/2,label_box_df['cx']+label_box_df['w']/2
    y1,y2=label_box_df['cy']-label_box_df['h']/2,label_box_df['cy']+label_box_df['h']/2
    overflow=pd.concat([(-x1).clip(lower=0),(x2-1).clip(lower=0),(-y1).clip(lower=0),(y2-1).clip(lower=0)],axis=1).max(axis=1)
    out_mask=overflow>EDGE_EPS

    keep0=~(nan_mask|class_mask|start_length_mask)
    fix_mask=out_mask&keep0
    max_overflow=float(overflow[fix_mask].max()) if fix_mask.any() else 0.0
    afterx1,afterx2=x1.clip(0,1),x2.clip(0,1)
    aftery1,aftery2=y1.clip(0,1),y2.clip(0,1)
    label_box_df.loc[fix_mask,'cx']=(afterx1+afterx2)/2
    label_box_df.loc[fix_mask,'cy']=(aftery1+aftery1)/2
    label_box_df.loc[fix_mask,'w']=afterx2-afterx1
    label_box_df.loc[fix_mask,'h']=aftery2-aftery1

    after_length_mask=fix_mask&((label_box_df['w']<=0)|(label_box_df['h']<=0))
    keep=keep0&~after_length_mask

    area=label_box_df['w']*label_box_df['h']
    tiny_area_mask=area<MIN_BOX_AREA
    aspect=label_box_df['w']/label_box_df['h'].replace(0,np.nan)
    aspect_mask=(aspect>MAX_ASPECT)|(aspect<(1/MAX_ASPECT))

    clean_df=label_box_df.loc[keep].copy()
    clean_df['class_id']=clean_df['class_id'].astype(int)
    clean_df['clipped']=out_mask[keep]
    clean_df['tiny_area']=tiny_area_mask[keep]
    clean_df['extreme_aspect']=aspect_mask[keep]

    issue_arr=np.full(len(clean_df),'',dtype=object)
    issue_arr[clean_df['clipped']] += 'clipped(标注框越界);'
    issue_arr[clean_df['tiny_area']] +='tiny_area(裁剪后标注框面积过小);'
    issue_arr[clean_df['extreme_aspect']] +='extreme_aspect(裁剪后标注框长宽比极大或极小)'
    clean_df['issue']=pd.Series(issue_arr,index=clean_df.index).str.rstrip(";")

    # clean_df.to_csv(TAB_DIR / "清洗后图像标注框信息表.csv", index=False, encoding="utf-8-sig")

    issues_df=pd.DataFrame([
        {"issue":"空值/非数值","count":int(nan_mask.sum()),"action":"删除","detail":""},
        {"issue":"class_id越界", "count":int(class_mask.sum()), "action":"删除", "detail":"class_id的合法范围为[0,1]"},
        {"issue":"原始宽/高小于等于0", "count":int(start_length_mask.sum()), "action":"删除", "detail":"基于裁剪前的标注框"},
        {"issue":"裁剪后宽/高小于等于0", "count":int(after_length_mask.sum()), "action":"删除", "detail":"基于裁剪后的标注框"},
        {"issue":"框的长宽越界", "count":int((out_mask&keep).sum()), "action":"裁剪标注框并重算标注中心与宽高", "detail":f"标注框最大的越界幅度为{max_overflow:.6f},这里不包括前面删除的行"},
        {"issue":"标注框面积极小", "count":int((tiny_area_mask&keep).sum()), "action":"保留", "detail":f"这些极小框的面积<{MIN_BOX_AREA},这里不包括前面删除的行"},
        {"issue":"标注框长宽比极端", "count":int((aspect_mask&keep).sum()), "action":"保留", "detail":f"这些极端长宽比的范围是<{1/MAX_ASPECT:.3f}或>{MAX_ASPECT},这里不包括前面删除的行"}
    ])


    return clean_df,issues_df

def image_read_unicode(path):
    image_data=np.fromfile(str(path),dtype=np.uint8)
    return cv2.imdecode(image_data,cv2.IMREAD_COLOR)

def dhash64(image,hash_size=8):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    resized=cv2.resize(gray,(hash_size+1,hash_size),interpolation=cv2.INTER_AREA)
    diff=resized[:,1:]>resized[:,:-1]
    return int.from_bytes(np.packbits(diff.flatten()).tobytes(),'big')

def compute_hash_table():
    if (TAB_DIR/"图像的差分哈希信息表.csv").exists():
        hash_df = pd.read_csv(TAB_DIR/"图像的差分哈希信息表.csv", dtype={"dhash": str})
        return hash_df

    rows=[]
    for split in SPLITS:
        for p in sorted((BASE_DIR/split/'images').glob("*.jpg")):
            image=image_read_unicode(p)
            rows.append({
                "split":split,
                "image":p.stem,
                "dhash64":f"{dhash64(image):016x}" if image is not None else "",
                "file_bytes":p.stat().st_size
            })
    hash_df=pd.DataFrame(rows)
    # hash_df.to_csv(TAB_DIR/"图像的差分哈希信息表.csv",index=False,encoding="utf-8-sig")
    return hash_df

def detect_duplication_images(hash_df):
    rows=[]
    valid=hash_df[hash_df['dhash64'].astype(str).str.len()==16]
    for value,group in valid.groupby('dhash64'):
        if len(group)<2:
            continue
        records=group.to_dict('records')
        for i in range(len(records)):
            for j in range(i+1,len(records)):
                a,b=records[i],records[j]
                rows.append({
                    "dhash64":value,
                    "split1":a['split'],
                    'image1':a['image'],
                    'split2':b['split'],
                    'image2':b['image'],
                    'same_bytes':a['file_bytes']==b['file_bytes'],
                    'cross_split':a['split']!=b['split']
                })
    columns = ["dhash64", "split1", "image1", "split2", "image2", "same_bytes", "cross_split"]
    duplication_df = pd.DataFrame(rows, columns=columns)
    #duplication_df.to_csv(TAB_DIR / "重复图像信息表.csv", index=False, encoding="utf-8-sig")

    duplication_group_count=int(duplication_df['dhash64'].nunique()) if len(duplication_df) else 0
    cross_split_count=int(duplication_df['cross_split'].sum()) if len(duplication_df) else 0
    same_bytes_count=int(duplication_df['same_bytes'].sum()) if len(duplication_df) else 0
    cross_split_group=int(valid.groupby('dhash64')['split'].nunique().gt(1).sum())
    print(f"输入 {len(hash_df):,} 个图像差分哈希信息，经重复与近重复图像检测后")
    print(f"共有{duplication_group_count}个重复组，共成对 {len(duplication_df)} 个")
    print(f"其中图像同字节共{same_bytes_count} 对，近重复图像共 {len(duplication_df) - same_bytes_count} 对")
    print(f"跨split(划分)共{cross_split_count} 对,涉及 {cross_split_group} 组")

    return duplication_df

def class_handle_strategy(class_distribution):
    class_df=class_distribution.dropna(subset=['class_id']).copy()
    class_df['class_id']=class_df['class_id'].astype(int)
    class_df = class_df.sort_values("total", ascending=False).reset_index(drop=True)
    class_df["ratio_to_max"] = (class_df["total"] / class_df["total"].max()).round(4)
    all_class_count, n_cls = int(class_df["total"].sum()), len(class_df)
    class_df["weight_balanced"] = (all_class_count / (n_cls * class_df["total"])).round(4)
    class_df["strategy"] = np.select(
        [class_df["total"] < TAIL_MERGE, class_df["total"] < TAIL_WEIGHT],
        ["样本量极低：与其它类别合并候选 / 仅保留统计信息，不参与模型训练", "样本量偏低：过采样扩充样本/对类别进行加权"],
        default="样本充足：不做特殊处理，直接参与模型训练",
    )
    # class_df.to_csv(TAB_DIR / "类别处理策略表.csv", index=False, encoding="utf-8-sig")
    return class_df

def build_presence_matrix(labels_parse_df, images_images_manifest, n_classes=N_CLASSES):
    """构建图像级 0/1 出现矩阵（行=图像，列=类别），是 12.6 与 12.7 的共同输入。"""
    index_df = images_images_manifest[["split", "image_filename"]].copy()
    index_df["image"] = index_df["image_filename"].map(lambda s: Path(s).stem)

    pairs = labels_parse_df[["split", "image", "class_id"]].drop_duplicates()
    pairs["value"] = 1
    presence_df = pairs.pivot_table(index=["split", "image"], columns="class_id",
                                    values="value", fill_value=0)
    presence_df = presence_df.reindex(columns=range(n_classes), fill_value=0)
    presence_df = presence_df.reindex(pd.MultiIndex.from_frame(index_df[["split", "image"]]),
                                      fill_value=0).astype(np.uint8)
    presence_df.columns = [f"class_{c}" for c in presence_df.columns]

    #把对应的split与image也放入表中
    # out_df = presence_df.reset_index()
    # out_df.to_csv(TAB_DIR / "图像类别透视图.csv", index=False, encoding="utf-8-sig")

    return presence_df

def benjamini_hochberg(p_values, alpha=0.05):
    """Benjamini-Hochberg FDR 校正：返回 q 值（与输入同序），控制假发现比例。"""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(n)
    out[order] = q
    return out

def analyze_class_collinearity(presence_df, class_distribution_df):
    cls = class_distribution_df.dropna(subset=["class_id"]).sort_values("class_id")
    names = cls["class_name"].tolist()
    matrix = presence_df.values.astype(bool)

    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = matrix[:, i], matrix[:, j]
            table = np.array([[int((a & b).sum()), int((a & ~b).sum())],
                              [int((~a & b).sum()), int((~a & ~b).sum())]])
            if table.sum() == 0 or table[0].sum() == 0 or table[1].sum() == 0 \
                    or table[:, 0].sum() == 0 or table[:, 1].sum() == 0:
                continue
            chi2, p, _, expected = chi2_contingency(table, correction=False)
            n = int(table.sum())
            cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
            mi = mutual_info_score(a.astype(int), b.astype(int))
            rows.append({
                "class1": names[i], "class2": names[j],
                "both_count": int(table[0, 0]),
                "only_1": int(table[0, 1]), "only_2": int(table[1, 0]),
                "chi2": round(float(chi2), 2), "p_value": float(p),
                "cramers_v": round(float(cramers_v), 4),
                "mutual_info": round(float(mi), 6),
                "min_expected": round(float(expected.min()), 2),
            })
    collinearity_df = pd.DataFrame(rows)
    if len(collinearity_df) == 0:
        print("ROD障碍物数据集无共现类别对，跳过共现/线分析")
        return collinearity_df

    collinearity_df["low_expected"] = collinearity_df["min_expected"] < MIN_EXPECTED
    collinearity_df["q_value"] = benjamini_hochberg(collinearity_df["p_value"]).round(6)
    collinearity_df = collinearity_df.sort_values("cramers_v", ascending=False)
    # collinearity_df.to_csv(TAB_DIR / "类别共线分析表.csv", index=False, encoding="utf-8-sig")

    n_sig = int((collinearity_df["q_value"] < 0.05).sum())
    n_reliable = int(((collinearity_df["q_value"] < 0.05) & ~collinearity_df["low_expected"]).sum())
    n_strong = int((collinearity_df["cramers_v"] >= 0.20).sum())
    print(f"ROD障碍物数据集共现/线类别对共 {len(collinearity_df):,} 对")
    print(f"通过BH过程处理后，校正后的q值<0.05 显著共{n_sig:,} 对")
    print(f"（期望频数全部>=5 的可靠对共{n_reliable:,}对）")
    print(f"Cramér's V值>=0.10 共 {int((collinearity_df['cramers_v'] >= 0.10).sum()):,} 对")
    print(f"Cramér's V值>=0.20 共 {n_strong:,} 对")
    return collinearity_df

def build_image_feature_table(labels_parse_df, images_images_manifest, class_distribution_df, n_classes=N_CLASSES):
    before = len(images_images_manifest)
    names = (class_distribution_df.dropna(subset=["class_id"])
             .sort_values("class_id")["class_name"].tolist())

    labels_parse_df = labels_parse_df.assign(area=labels_parse_df["w"] * labels_parse_df["h"])
    stats = (labels_parse_df.groupby(["split", "image"])
             .agg(n_objects_label=("class_id", "size"),
                  n_classes=("class_id", "nunique"),
                  area_mean=("area", "mean"), area_max=("area", "max"),
                  area_std=("area", "std"),
                  cx_mean=("cx", "mean"), cy_mean=("cy", "mean"),
                  cx_std=("cx", "std"), cy_std=("cy", "std"))
             .round(4).reset_index())

    index_df = images_images_manifest[["split", "image_filename", "num_objects"]].copy()
    index_df["image"] = index_df["image_filename"].map(lambda s: Path(s).stem)
    feature_df = index_df.merge(stats, on=["split", "image"], how="left")

    # 与第 11 节 plot_object_count 的断言保持同一口径：manifest 目标数 == 标注行数
    check = feature_df["num_objects"] == feature_df["n_objects_label"].fillna(0).astype(int)
    feature_df = feature_df.drop(columns=["n_objects_label"])

    stat_cols = ["n_classes", "area_mean", "area_max", "area_std",
                 "cx_mean", "cy_mean", "cx_std", "cy_std"]
    feature_df[stat_cols] = feature_df[stat_cols].fillna(0)   # 空标注图像：无目标统计，记 0

    presence_df = build_presence_matrix(labels_parse_df, images_images_manifest, n_classes).reset_index()
    feature_df = feature_df.merge(presence_df, on=["split", "image"], how="left")
    onehot_cols = [c for c in feature_df.columns if c.startswith("class_")]
    feature_df[onehot_cols] = feature_df[onehot_cols].fillna(0).astype(np.uint8)

    # 哑变量共线处理：保留全部 K 列时每行 sum=1，设计矩阵完全共线（秩亏），故去掉首列
    dropped_col, kept = onehot_cols[0], onehot_cols[1:]
    feature_df = feature_df.drop(columns=[dropped_col])
    for c in kept:
        feature_df = feature_df.rename(columns={c: f"has_{names[int(c.split('_')[1])]}"})

    # feature_df.to_csv(TAB_DIR / "图像级特征表.csv", index=False, encoding="utf-8-sig")

    has_cols = [c for c in feature_df.columns if c.startswith("has_")]
    corr_with_count = float(feature_df["num_objects"].corr(feature_df[has_cols].sum(axis=1)))
    ind_corr = feature_df[has_cols].corr().abs().to_numpy(copy=True)
    np.fill_diagonal(ind_corr, 0.0)
    max_ind_corr = float(ind_corr.max()) if ind_corr.size else 0.0
    print(f"ROD障碍物数据集原始图像共 {before:,} 张 -> 图像级特征表 {len(feature_df):,} 行 × {feature_df.shape[1]} 列；")
    print(f"类别存在标记原始 one-hot共{len(onehot_cols)} 列 -> 保留 {len(kept)} 列（移除 {dropped_col} 以规避共线性）；")
    print(f"has_* 类别特征两两之间最大相关系数 = {max_ind_corr:.3f}；")
    print(f"一张图中has_* 特征总数与图内障碍物数量的相关系数 = {corr_with_count:.3f}")
    return feature_df

def fit_train_scaler(feature_df, id_cols=("split", "image_filename", "image")):
    # 仅在 train 上拟合 StandardScaler，再变换全部图像，避免信息泄漏。
    scale_cols = [c for c in feature_df.columns
                  if c not in id_cols and not c.startswith("has_")]
    train_mask = feature_df["split"] == "train"

    scaler = StandardScaler()
    scaler.fit(feature_df.loc[train_mask, scale_cols])
    scaled_df = feature_df.copy()
    scaled_df[scale_cols] = scaler.transform(feature_df[scale_cols])
    scaled_df.to_csv(TAB_DIR / "图像级特征表_标准化.csv", index=False, encoding="utf-8-sig")

    params_df = pd.DataFrame({"feature": scale_cols,
                              "mean": scaler.mean_.round(6),
                              "scale": scaler.scale_.round(6)})
    params_df.to_csv(TAB_DIR / "图像级特征标准化参数表.csv", index=False, encoding="utf-8-sig")
    print(f"ROD障碍物数据集：对 {len(scale_cols)} 个连续数值特征进行标准化；")
    print(f"标准化器仅基于训练集 {int(train_mask.sum()):,} 张图像拟合，之后应用至全部样本；")
    print(f"标准化后特征表共 {len(scaled_df):,} 行 × {scaled_df.shape[1]} 列。")
    return scaled_df, params_df


if __name__=="__main__":
    print("=" * 100)
    print("ROD障碍物数据集(YOLO 室内/室外环境及街道景观障碍检测数据集)————数据清洗与预处理过程")
    print("=" * 100)

    class_distribution=pd.read_csv(BASE_DIR/"class_distribution.csv")
    images_manifest=pd.read_csv(BASE_DIR/"images_manifest.csv")
    labels_box_information=pd.read_csv(OUT_DIR/"tables/图像标注框信息表.csv")
    images_resolution_information=pd.read_csv(OUT_DIR/"tables/图像分辨率信息表.csv")

    # print(class_distribution.head(10).to_string())
    # print("\n")
    # print(images_manifest.head(10).to_string())
    # print("\n")
    # print(labels_box_information.head(10).to_string())
    # print("\n")
    # print(images_resolution_information.head(10).to_string())

    images_labels_pair_df=build_pairing_table()
    before,after=len(images_labels_pair_df),int((images_labels_pair_df['status']=="ok").sum())
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集的图像_标注配对校验")
    print("=" * 100)
    print(f"共有{before}对图像_标注对，可用的图像_标注对数量为{after}")
    print(f"有{int((images_labels_pair_df['status']=='empty_label').sum())}对空标注对")
    print(f"有{int((images_labels_pair_df['status']=='missing_label').sum())}对缺标注（只有图像）")
    print(f"有{int((images_labels_pair_df['status']=='missing_image').sum())}对孤标注（只有标注）")

    clean_df,issues_df=clean_label_box(labels_box_information,25)
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集的标注框合法性校验与越界修复")
    print("=" * 100)
    print("图像标注框的清洗过程:")
    print(issues_df.to_string())
    print("\n")
    print("清洗后的图像标注框信息表(前15条为例):")
    print(clean_df.head(15).to_string())

    hash_df = compute_hash_table()
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集的重复与近重复图像检测")
    print("=" * 100)
    print("ROD障碍物数据集图像的差分哈希信息表(前15条):")
    print(hash_df.head(15).to_string())
    print("\n")
    duplication_df = detect_duplication_images(hash_df)
    print("ROD障碍物数据集重复图像信息:")
    print(duplication_df.head(15).to_string())

    class_df=class_handle_strategy(class_distribution)
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集的类别处理策略")
    print("=" * 100)
    print(class_df.to_string(index=False))

    presence_df=build_presence_matrix(labels_box_information,images_manifest)
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集的类别共现与共线分析")
    print("=" * 100)
    print("ROD障碍物数据集类别共现/线分析信息：")
    collinearity_df = analyze_class_collinearity(presence_df, class_distribution)
    print(collinearity_df.head(5).to_string())

    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集的图像级特征构造")
    print("=" * 100)
    print("ROD障碍物数据集的图像级特征构造信息:")
    feature_df = build_image_feature_table(labels_box_information, images_manifest, class_distribution)
    print(feature_df.head(5).to_string())

    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集的数值统计列特征标准化")
    print("=" * 100)
    scaled_df, scaler_params_df = fit_train_scaler(feature_df)
    print("ROD障碍物数据集的图像级特征标准化信息(前5行):")
    print(scaled_df.head(5).to_string())
    print("ROD障碍物数据集的图像级特征标准化参数(前5行):")
    print(scaler_params_df.head(5).to_string())

