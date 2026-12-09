# -*- coding: utf-8 -*-
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

sns.set_style("whitegrid")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore")

BASE_DIR = Path(r"D:/NCU/数据挖掘/期末大作业/CourseProjectforDataMining/data/archive/ROD-Dataset/dataset")
OUT_DIR  = Path(r"D:/NCU/数据挖掘/期末大作业/CourseProjectforDataMining/output")
FIG_DIR, TAB_DIR, SUM_DIR = OUT_DIR / "figures", OUT_DIR / "tables",OUT_DIR / "summary"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)
SUM_DIR.mkdir(parents=True,exist_ok=True)
SPLITS = ["train", "valid", "test"]

def plot_class_distribution(class_distribution):
    total_row=class_distribution[class_distribution['class_name']=='TOTAL'].iloc[0]
    sizes=[total_row['train'],total_row['valid'],total_row['test']]
    labels=['Train','Valid','Test']
    colors = ["#4c72b0", "#dd8452", "#55a868"]

    # fig,ax=plt.subplots(figsize=(8,8))
    # wedges,labels,autotexts=ax.pie(
    #     sizes,
    #     labels=labels,
    #     colors=colors,
    #     autopct=lambda p:f"{p:.1f}%\n({int(round(p*sum(sizes)/100,0))})个",
    #     startangle=140,
    #     explode=(0.05,0,0),
    #     shadow=False,
    #     textprops={'fontsize':14}
    # )
    # for autotext in autotexts:
    #     autotext.set_fontsize(14)
    # ax.set_title("ROD障碍物数据集整体划分占比 (Train / Valid / Test)",fontsize=16,pad=20)
    # ax.axis("equal")
    # plt.tight_layout()
    # plt.savefig(FIG_DIR/"ROD障碍物数据集整体划分占比图",dpi=200)
    # plt.show()


    class_distribution=class_distribution.dropna(subset=['class_id']).copy()
    class_distribution['class_id']=class_distribution['class_id'].astype(int)
    class_distribution=class_distribution.sort_values("total",ascending=True)

    # fig,ax=plt.subplots(figsize=(8,8))
    # ax.barh(class_distribution['class_name'],class_distribution['total'], color="#4c72b0", edgecolor="black", alpha=0.7)
    # for y,x in enumerate(class_distribution['total']):
    #     ax.text(x+80,y,f"{x}",va="center",fontsize=8)
    # mean,std=class_distribution['total'].mean(),class_distribution['total'].std()
    # ax.axvline(mean,ls="--",c="darkblue",lw=1,label=f"均值{mean:.0f}")
    # ax.axvline(mean+2*std,ls=":",c="crimson", lw=1, label=f"均值+2σ {mean + 2 * std:.0f}")
    # ax.set_xlabel("标注框数量")
    # ax.set_ylabel("类别名称")
    # ax.set_title("25类障碍物标注框数量分布")
    # ax.legend()
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集25类障碍物标注框数量分布水平条形图", dpi=200)
    # plt.show()

    # fig,ax=plt.subplots(figsize=(8,8))
    # ax.hist(class_distribution['total'],bins=12, color="#4c72b0", edgecolor="black", alpha=0.7)
    # ax.set_xlabel("类别标注框总数")
    # ax.set_ylabel("类别个数")
    # ax.set_title("类别规模直方图（长尾结构）")
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集类别规模直方图（长尾结构）", dpi=200)
    # plt.show()

    # fig,ax=plt.subplots(figsize=(8,8))
    # sns.boxplot(y=class_distribution['total'],ax=ax,color="#4c72b0")
    # ax.set_ylabel("类别标注框总数")
    # ax.set_title("类别规模箱线图")
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集类别规模箱线图", dpi=200)
    # plt.show()
    Q1=class_distribution['total'].quantile(q=0.25)
    Q3=class_distribution['total'].quantile(q=0.75)
    low_limit=Q1-1.5*(Q3-Q1)
    high_limit=Q3+1.5*(Q3-Q1)
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集类别规模异常值如下：")
    print("=" * 100)
    outpoint=class_distribution[['class_name','total']][(class_distribution['total']>high_limit)|(class_distribution['total']<low_limit)]
    print(outpoint.to_string(index=False))

    per_class_split=class_distribution[['train','valid','test']].div(class_distribution['total'],axis=0)
    # fig,ax=plt.subplots(figsize=(12,8))
    # bottom=np.zeros(len(per_class_split))
    # for col,alpha_col in zip(['train','valid','test'],[0.9,0.6,0.3]):
    #     ax.bar(class_distribution['class_name'],per_class_split[col],bottom=bottom,label=col,color="#4c72b0", edgecolor="black", alpha=alpha_col)
    #     bottom+=per_class_split[col]
    # ax.set_xlabel("类别名称")
    # ax.set_ylabel("所占比例")
    # ax.set_title("各类别在 train/valid/test 中的框数量占比")
    # ax.tick_params(axis="x", rotation=75)
    # ax.legend()
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集各类别在(train-valid-test)中的框数量占比", dpi=200)
    # plt.show()

    return {
        "imbalance_ratio":round(float(class_distribution['total'].max()/class_distribution['total'].min()),1),
        "top5":class_distribution.nlargest(5,"total")[["class_name","total"]],
        "bottom5":class_distribution.nsmallest(5,"total")[["class_name","total"]]
    }

#resolution————分辨率
def imread_unicode(path):
    image_data=np.fromfile(str(path),dtype=np.uint8)
    return cv2.imdecode(image_data,cv2.IMREAD_COLOR)

def collect_images_resolution(cache=True):
    cache_file=TAB_DIR/"图像分辨率信息表.csv"
    if cache and cache_file.exists():
        return pd.read_csv(cache_file)
    resolution_rows=[]
    for split in SPLITS:
        for p in sorted((BASE_DIR/split/"images").glob("*.jpg")):
            img=imread_unicode(p)
            if img is None:
                resolution_rows.append({
                    "split":split,
                    "file_path":f"{p.parent.parent.name}/{p.name}",
                    "height":np.nan,
                    "width":np.nan,
                    "channels":np.nan,
                    "aspect_radio":np.nan
                })
                continue
            resolution_rows.append({
                "split": split,
                "file_path":f"{p.parent.parent.name}/{p.name}",
                "height": img.shape[0],
                "width": img.shape[1],
                "channels": img.shape[2],
                "aspect_radio":round(img.shape[1]/img.shape[0],2)
            })
    image_resolution_df=pd.DataFrame(resolution_rows)
    image_resolution_df.to_csv(cache_file,index=False,encoding="utf-8-sig")
    return image_resolution_df

def plot_resolution(image_resolution_df): 
    # fig,ax=plt.subplots(figsize=(8,8))
    # ax.hist(image_resolution_df['height'].dropna(),bins=50,color="#4c72b0", edgecolor="black", alpha=0.7)
    # ax.set_xlabel("高度 H (px)")
    # ax.set_ylabel("图像数量")
    # ax.set_title("图像高度分布")
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集图像高度分布直方图", dpi=200)
    # plt.show()

    # fig, ax = plt.subplots(figsize=(8, 8))
    # ax.hist(image_resolution_df['width'].dropna(), bins=50, color="#4c72b0", edgecolor="black", alpha=0.7)
    # ax.set_xlabel("宽度 W (px)")
    # ax.set_ylabel("图像数量")
    # ax.set_title("图像宽度分布")
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集图像宽度分布直方图", dpi=200)
    # plt.show()

    # fig,ax=plt.subplots(figsize=(8,8))
    # ax.scatter(image_resolution_df['width'],image_resolution_df['height'], s=4, alpha=0.7, color="#4c72b0")
    # ax.set_xlabel("宽度 W (px)")
    # ax.set_ylabel("高度 H (px)")
    # ax.set_title("图像分辨率散点图 W × H")
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集图像分辨率散点图", dpi=200)
    # plt.show()

    resolution_analysis_result=(image_resolution_df['width'].astype("Int64").astype("str")+"x"+image_resolution_df['height'].astype("Int64").astype("str"))
    resolution_count_result=resolution_analysis_result.value_counts()
    resolution_top_9_count=resolution_count_result.head(5)
    resolution_other_count=resolution_count_result.iloc[5:].sum()
    resolution_pie_data=list(resolution_top_9_count.values)+[resolution_other_count]
    resolution_pie_index=list(resolution_top_9_count.index)+[f"其它{len(resolution_count_result)-5}种"]

    # "%1.1f%%":小数点前面的1表示小数点前面最少的位数（可以自动扩展），小数点后面的1表示小数点的位数
    # fig,ax=plt.subplots(figsize=(8,8))
    # wedges,labels,autotexts=ax.pie(
    #     resolution_pie_data,
    #     labels=resolution_pie_index,
    #     autopct="%1.1f%%",
    #     startangle=140,
    #     explode=(0.05, 0, 0,0,0,0),
    #     shadow=False,
    #     textprops={'fontsize': 14}
    # )
    # for autotext in autotexts:
    #     autotext.set_fontsize(14)
    # ax.set_title("ROD 数据集图像分辨率分布 (Top 9 + 其他)",fontsize=16,pad=20)
    # ax.axis("equal")
    # plt.tight_layout()
    # plt.savefig(FIG_DIR/"ROD障碍物数据集图像分辨率分布占比图",dpi=200)
    # plt.show()

    return resolution_count_result

def parse_label_file(path):
    labels_parse_df=[]
    text=path.read_text(encoding="utf-8".strip())
    if not text:
        return labels_parse_df
    for line in text.splitlines():
        parts=line.split()
        if not parts:
            continue
        class_id=int(float(parts[0]))
        coords=np.array(parts[1:],dtype=float)
        if coords.size == 4:
            fmt="bbox"
            cx,cy,w,h=coords
        else:
            fmt="polygon"
            xs=coords[0::2]
            ys=coords[1::2]
            xmin,ymin=xs.min(),ys.min()
            xmax,ymax=xs.max(),ys.max()
            cx=(xmin+xmax)/2
            cy=(ymin+ymax)/2
            w=xmax-xmin
            h=ymax-ymin
        labels_parse_df.append({
            "class_id":class_id,
            "cx":round(cx,3),
            "cy":round(cy,3),
            "w":round(w,3),
            "h":round(h,3),
            "format":fmt
        })
    return labels_parse_df

def load_all_labels():
    rows=[]
    for split in SPLITS:
        for path in sorted((BASE_DIR/split/"labels").glob("*.txt")):
            for line in parse_label_file(path):
                rows.append({
                    "split":split,
                    "image":path.stem,
                    "class_id":line["class_id"],
                    "cx":line["cx"],
                    "cy":line["cy"],
                    "w":line["w"],
                    "h":line["h"],
                    "format":line["format"]
                })
    df=pd.DataFrame(rows)
    df.to_csv(TAB_DIR/"图像标注框信息表.csv",index=False,encoding="utf-8-sig")

def plot_object_count(labels_parse_df,images_manifest):
    labels_cnt_df=(labels_parse_df.groupby(['split','image']).size().rename("num_objects")).reset_index().assign(image_filename=lambda d:d['image']+".jpg")
    manifest_cnt_df=(images_manifest[['split','image_filename','num_objects']]).rename(columns={"num_objects":"n_manifest"})
    cnt_df=manifest_cnt_df.merge(labels_cnt_df[['split',"image_filename","num_objects"]],on=['split','image_filename'],how="left")
    cnt_df['num_objects']=cnt_df['num_objects'].fillna(0).astype(int)
    assert(cnt_df['num_objects']==cnt_df['n_manifest']).all()

    # fig, ax = plt.subplots(figsize=(8, 8))
    # ax.hist(cnt_df["num_objects"], bins=range(0, int(cnt_df["num_objects"].max()) + 2),
    #         color="#4c72b0", edgecolor="black", alpha=0.7)
    # ax.axvline(cnt_df["num_objects"].mean(), ls="--",c="darkblue",lw=1,
    #            label=f"均值 {cnt_df['num_objects'].mean():.2f}")
    # ax.axvline(cnt_df["num_objects"].median(), ls=":",c="crimson", lw=1,
    #            label=f"中位数 {cnt_df['num_objects'].median():.0f}")
    # ax.set_yscale("log")
    # ax.set_xlabel("单图目标数")
    # ax.set_ylabel("图像数量（对数轴）")
    # ax.set_title("单图目标数量分布（24,326 张图像）")
    # ax.legend()
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集单图目标数量分布直方图", dpi=200)
    # plt.show()

    return cnt_df["num_objects"].describe().round(2)

def plot_label_box_size(labels_parse_df,class_distribution_df):
    names=(class_distribution_df.dropna(subset=['class_id'])).sort_values("class_id")["class_name"].tolist()
    object_size_df=labels_parse_df.copy()
    object_size_df["class_name"]=object_size_df['class_id'].map(dict(enumerate(names)))
    object_size_df["area"] = object_size_df["w"] * object_size_df["h"]

    # sample = object_size_df.sample(min(6000, len(object_size_df)), random_state=20)
    # palette_tab20 = sns.color_palette("tab20")
    # palette_set1 = sns.color_palette("Set1")
    # palette = palette_tab20 + palette_set1[:5]
    # fig, ax = plt.subplots(figsize=(8, 8))
    # for idx, (name, g) in enumerate(sample.groupby("class_name")):
    #     color = palette[idx]
    #     ax.scatter(g["w"], g["h"], s=6, alpha=0.45, color=color, label=name)
    # ax.set_xlabel("归一化宽度 w")
    # ax.set_ylabel("归一化高度 h")
    # ax.set_title("ROD障碍物数据集标注框宽-高散点图（抽样 6000 个目标，按类别着色）")
    # ax.legend(fontsize=6, markerscale=2, ncol=2, loc="upper right")
    # # fontsize设置图例字体大小, markerscale设置图例中图形到底放大倍数, ncol设置图例的列数, loc=设置图例的位置
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集标注框宽-高散点图", dpi=200, bbox_inches="tight")
    # # bbox_inches="tight"：自动裁剪画完图后多余的空白
    # plt.show()

    # fig, ax = plt.subplots(figsize=(11, 6))
    # sns.violinplot(data=object_size_df, x="class_name", y="area", order=names, ax=ax,
    #                cut=0, inner="quartile", density_norm="width")
    # # cut:控制小提琴的核密度曲线向外延伸的长度,为0表示小提琴轮廓只延伸到真实数据的最大、最小值，不向外推，默认 cut=2：密度曲线会向外延伸到数据范围之外
    # # inner:控制小提琴内部画什么标记,  `quartile`：在小提琴内部画出四分位数线（Q1、中位数、Q3 三条线）,`inner="box"`（里面画完整箱线）、`inner="point"`（画散点）、`inner=None`（内部不加任何标记）
    # # density_norm：控制小提琴的总宽度，`width`：每一把小提琴的总宽度统一一样宽，‘area':所有小提琴的总面积相等
    # ax.set_yscale("log")
    # ax.set_xlabel("类名")
    # ax.set_ylabel("归一化面积 w×h（对数轴）")
    # ax.set_title("各类别标注框面积分布")
    # ax.tick_params(axis="x", rotation=75)
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集各类别标注框面积分布小提琴图", dpi=150)
    # plt.show()
    #
    # fig, ax = plt.subplots(figsize=(8, 6))
    # ax.hist(object_size_df["area"], bins=60, color="#4c72b0", edgecolor="black", alpha=0.7)
    # ax.axvline(0.01, ls=":",c="crimson", lw=1, label="小目标阈值 area=0.01")
    # ax.set_yscale("log")
    # ax.set_xlabel("归一化面积 w×h")
    # ax.set_ylabel("目标数量（对数轴）")
    # ax.set_title("标注框面积总体分布")
    # ax.legend()
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集标注框面积总体分布直方图", dpi=200)
    # plt.show()

    return { "area_median": round(float(object_size_df["area"].median()), 4),
            "small_objects_count": int((object_size_df["area"] < 0.01).sum()),
            "small_ratio": round(float((object_size_df["area"] < 0.01).mean()), 4)}

def hist2d(class_position):
    h,_,_=np.histogram2d(class_position["cx"],class_position["cy"],bins=20,range=[[0,1],[0,1]])
    return h

def plot_label_box_position(labels_parse_df,class_distribution_df):
    # fig, ax = plt.subplots(figsize=(8, 8))
    # im = ax.imshow(hist2d(labels_parse_df), origin="upper", extent=[0, 1, 1, 0], cmap="Blues")
    # # imshow:把刚才算出来的 20×20 的二维数字矩阵，渲染成一张彩色图片（热力图）画在坐标系里。
    # # extent=[0, 1, 1, 0]：强制规定坐标轴的范围。 这个列表的顺序是 [左, 右, 下, 上],意思是矩阵的左上角在 (0, 0)，右下角在 (1, 1)，这个是计算机图像研究方向规定的
    # # origin="upper"：把矩阵的第一行（索引 0）画在最上面
    # ax.set_xlabel("归一化cx")
    # ax.set_ylabel("归一化cy（0 为图像顶部）")
    # ax.set_title("全体标注框中心位置 2D 热力图")
    # fig.colorbar(im, ax=ax, label="目标数量")
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集全体标注框中心位置 2D 热力图", dpi=150)
    # plt.show()

    class_names=class_distribution_df.dropna(subset=['class_id']).sort_values('class_id')
    # fig,axes=plt.subplots(5,5,figsize=(22,22))
    # axes=axes.flatten()
    # for i in range(25):
    #     class_name=class_distribution_df[class_distribution_df['class_id']==i].iloc[0]['class_name']
    #     class_label_box=labels_parse_df[labels_parse_df['class_id']==i]
    #     im=axes[i].imshow(hist2d(class_label_box),origin="upper",extent=[0,1,1,0],cmap="Blues")
    #     axes[i].set_xlabel("归一化cx",fontsize=9)
    #     axes[i].set_ylabel("归一化cy（0 为图像顶部）",fontsize=9)
    #     axes[i].set_title(f"{class_name}类标注框中心位置 2D 热力图",fontsize=11)
    #     fig.colorbar(im, ax=axes[i], label="目标数量")
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集每类标注框中心位置 2D 热力图", dpi=200)
    # plt.show()

    label_box_position_df=[]
    class_names=class_names['class_name']
    for i in range(25):
        class_label=labels_parse_df[labels_parse_df['class_id']==i]
        label_box_position_df.append({
            'class_name':class_names[i],
            'cx_p10':class_label['cx'].quantile(0.1).round(2).tolist(),
            'cx_p50': class_label['cx'].quantile(0.5).round(2).tolist(),
            'cx_p90': class_label['cx'].quantile(0.9).round(2).tolist(),
            'cy_p10': class_label['cy'].quantile(0.1).round(2).tolist(),
            'cy_p50': class_label['cy'].quantile(0.5).round(2).tolist(),
            'cy_p90': class_label['cy'].quantile(0.9).round(2).tolist(),
        })
    label_box_position_df=pd.DataFrame(label_box_position_df)
    label_box_position_df.to_csv(TAB_DIR / "每类图像标注框位置信息表.csv", index=False, encoding="utf-8-sig")

def plot_class_cooccurrence(labels_parse_df,class_distribution_df,n_images):
    class_names=class_distribution_df.dropna(subset=['class_id']).sort_values('class_id')['class_name'].tolist()
    class_count=len(class_names)
    cooccurrence=np.zeros((class_count,class_count),dtype=int)
    for _,class_box in labels_parse_df.groupby(['split','image']):
        co_class=sorted(set(class_box['class_id']))
        for i in co_class:
            for j in co_class:
                cooccurrence[i][j]+=1
    support=cooccurrence/n_images

    # fig, ax = plt.subplots(figsize=(11, 10))
    # sns.heatmap(cooccurrence, xticklabels=class_names, yticklabels=class_names, cmap="Blues",
    #             square=True, cbar_kws={"label": "共现支持度", "shrink": 0.8}, ax=ax)
    # # square=True:让每一个小格子都是正方形，cbar_kws={"label": "共现支持度","shrink":0.8}:`cbar_kws` 是传给颜色条的参数字典。
    # # `"label"` 就是颜色条旁边的文字说明,"shrink"为缩放大小
    # ax.set_title("25×25类别共现支持度矩阵")
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集25×25类别共现支持度矩阵", dpi=150)
    # plt.show()

    pairs=[]
    for i in range(class_count):
        for j in range(i+1,class_count):
            pairs.append((class_names[i],class_names[j],int(cooccurrence[i][j]),round(float(support[i][j]),4)))
    pairs_df=pd.DataFrame(pairs,columns=['class1',"class2","count","support"])
    pairs_df=pairs_df[pairs_df['count']>0]

    # fig, ax = plt.subplots(figsize=(8, 8))
    # sns.barplot(data=pairs_df, y=pairs_df["class1"] + " + " + pairs_df["class1"], x="support",
    #             ax=ax,  color="#4c72b0", edgecolor="black", alpha=0.7,errorbar=None)
    # ax.set_xlabel("共现支持度")
    # ax.set_ylabel("共现类别")
    # ax.set_title("共现类别对")
    # fig.tight_layout()
    # fig.savefig(FIG_DIR / "ROD障碍物数据集共现类别对数量分布水平条形图", dpi=200)
    # plt.show()

    pairs_df.to_csv(TAB_DIR / "类别共现频率信息表.csv", index=False, encoding="utf-8-sig")

def check_split_consistency(labels_parse_df,class_distribution_df):
    class_names = (class_distribution_df.dropna(subset=["class_id"])
             .sort_values("class_id")["class_name"].tolist())
    consistency_table = (pd.crosstab(labels_parse_df["class_id"], labels_parse_df["split"])
             .reindex(columns=SPLITS).fillna(0))

    # chi2(卡方统计量):**把所有格子里【真实观测数量】和【理论期望数量】的差距汇总得到的一个总分**
    # p(p 值):**在原假设成立（类别和 split 相互独立，三个 split 分布一致）的前提下，仅仅靠随机波动，得到当前这么大、甚至更大 chi2 的概率。**
    # dof(自由度):公式：`dof = (行数 − 1) × (列数 − 1)`,是卡方分布的 “身份参数”，决定了卡方分布长什么样
    # _(期望频数表 expected frequencies):第四个返回值，是一个和你 table 形状一模一样的数组，里面每个数字就是前面说的**理论期望频数**。
    chi2, p, dof, _ = chi2_contingency(consistency_table.values)
    n = consistency_table.values.sum()
    cramers_v = np.sqrt(chi2 / (n * (min(consistency_table.shape) - 1)))
    return {"chi2": round(float(chi2), 2),
            "p_value": float(p),
            "dof": int(dof),
            "cramers_v": round(float(cramers_v), 4)
            }


if __name__ == "__main__":
    print("=" * 100)
    print("ROD障碍物数据集(YOLO 室内/室外环境及街道景观障碍检测数据集)————数据探索性数据分析过程")
    print("=" * 100)

    class_distribution_df = pd.read_csv(BASE_DIR / "class_distribution.csv")
    images_manifest = pd.read_csv(BASE_DIR / "images_manifest.csv")

    class_analysis_result=plot_class_distribution(class_distribution_df)
    class_analysis_result_dict={"imbalance_ratio":"类别不平衡度","Top5":"标注数量最多的5个类别","Bottom5":"标注数量最少的5个类别"}
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集类别分布均衡性分析：")
    print("=" * 100)
    print(f"imbalance_ratio:{class_analysis_result.get('imbalance_ratio')}")
    print(f"Top5:\n{class_analysis_result.get('top5')}")
    print(f"Bottom5:\n{class_analysis_result.get('bottom5')}")
    print(class_analysis_result_dict)

    image_resolution_df=collect_images_resolution()
    resolution_analysis_result=plot_resolution(image_resolution_df)
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集图像分辨率分布分析：")
    print("=" * 100)
    print("分辨率数量最多的10种:")
    print(resolution_analysis_result.head(10).to_string())

    # load_all_labels()
    labels_parse_df = pd.read_csv(TAB_DIR / "图像标注框信息表.csv")

    object_count_describe=plot_object_count(labels_parse_df,images_manifest)
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集单图目标数量分析：")
    print("=" * 100)
    print(object_count_describe)

    label_box_size_df=plot_label_box_size(labels_parse_df,class_distribution_df)
    label_box_size_dict={"area_median":"标准框面积中位数","small_objects_count":"小面积标注框数量","small_ratio":"小面积标注框所占比"}
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集标注框尺寸分布分析：")
    print("=" * 100)
    print(label_box_size_df)
    print(label_box_size_dict)

    #plot_label_box_position(labels_parse_df,class_distribution_df)
    label_box_position_df =pd.read_csv(TAB_DIR / "每类图像标注框位置信息表.csv")
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集标注框位置分布分析：")
    print("=" * 100)
    print(label_box_position_df.to_string())

    # plot_class_cooccurrence(labels_parse_df,class_distribution_df,len(images_manifest))
    cooccurrence_pair_df = pd.read_csv(TAB_DIR / "类别共现频率信息表.csv")
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集类别共现频率分析：")
    print("=" * 100)
    print(cooccurrence_pair_df)

    split_contingency=check_split_consistency(labels_parse_df,class_distribution_df)
    split_contingency_dict={"chi2": "卡方统计量","p_value":"p值","dof": "自由度","cramers_v": "cramers_v"}
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集Split 分布一致性分析：")
    print("=" * 100)
    print(split_contingency)
    print(split_contingency_dict)


