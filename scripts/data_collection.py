# -*- coding: gbk -*-

from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import yaml

BASE_DIR = Path(r"D:/NCU/数据挖掘/期末大作业/archive/ROD-Dataset/dataset")
OUT_DIR  = Path(r"D:/NCU/数据挖掘/期末大作业/output")
SUM_DIR  = OUT_DIR / "summary"
SUM_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "valid", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}

def load_class_info():
    class_info=yaml.safe_load((BASE_DIR/"data.yaml").read_text(encoding="utf-8"))
    return class_info

def load_metadata():
    class_distribution_df=pd.read_csv(BASE_DIR/"class_distribution.csv")
    images_manifest_df=pd.read_csv(BASE_DIR/"images_manifest.csv")
    rename_map_df=pd.read_csv(BASE_DIR/"rename_map.csv")
    return class_distribution_df,images_manifest_df,rename_map_df

def split_image_label(split):
    img_dir=BASE_DIR/split/"images"
    lbl_dir=BASE_DIR/split/"labels"
    images={p.stem:p for p in img_dir.iterdir() if p.suffix in IMG_EXTS}
    labels={p.stem:p for p in lbl_dir.iterdir() if p.suffix ==".txt"}
    return images,labels

def check_image_label_pair():
    rows=[]
    for split in SPLITS:
        images,labels=split_image_label(split)
        only_images=set(images)-set(labels)
        only_labels=set(labels)-set(images)
        empty=sum(1 for p in labels.values() if p.stat().st_size==0)
        rows.append(
            {
                "split":split,
                "images_count":len(images),
                "labels_count":len(labels),
                "only_images_count":len(only_images),
                "only_labels_count":len(only_labels),
                "empty_label_count":empty
            }
        )
    return pd.DataFrame(rows)

def label_count_check(class_distribution_df,images_manifest_df):
    # 交叉验证:看下载的数据集中两个主要表的所展示的label文件数是否相等
    distribution_total_row=class_distribution_df[class_distribution_df["class_name"]=="TOTAL"].iloc[0]
    distribution_label_total=distribution_total_row["total"]

    manifest_label_total=int(images_manifest_df["num_objects"].sum())

    return distribution_label_total,manifest_label_total

def parse_label(path):
    labels_parse=[]
    text=path.read_text(encoding="utf-8").strip()
    if not text:
        return labels_parse
    for line in text.splitlines():
        parts=line.split()
        if not parts:
            continue
        class_id=int(float(parts[0]))
        behind=np.array(parts[1:],dtype=float)
        if behind.size==4:
            fmt="bbox"
        elif behind.size==6:
            fmt="polygon"
        else:
            continue
        labels_parse.append({"class_id":class_id,"format":fmt})
    return labels_parse

def random_label_parse_check(n=20,seed=20):
    random.seed(seed)
    all_label_files=[]
    for split in SPLITS:
        all_label_files.extend((BASE_DIR/split/"labels").glob("*.txt"))
    selected_label_files=random.sample(all_label_files,n)
    selected_label_parse=[]
    for path in selected_label_files:
        labels_parse=parse_label(path)
        selected_label_parse.append({
            "file":f"{path.parent.parent.name}/{path.name}",
            "object_count":len(labels_parse),
            "class_id":sorted({i['class_id'] for i in labels_parse}),
            "bbox_count":sum(1 for i in labels_parse if i["format"]=="bbox"),
            "polygon_count":sum(1 for i in labels_parse if i["format"]=="polygon")
        })
    return pd.DataFrame(selected_label_parse)

def get_data_core_information(class_distribution_df,images_manifest_df,images_labels_pair_df,class_info):
    distribution_df=class_distribution_df.dropna(subset=['class_id']).copy()
    max_count_class=distribution_df.loc[distribution_df['total'].idxmax(),'class_name']
    min_count_class=distribution_df.loc[distribution_df['total'].idxmin(),'class_name']
    imbalance=round(distribution_df['total'].min()/distribution_df['total'].max(),2)

    data_information={
        "dataset":"ROD-Dataset (Obstacle Detection Dataset)",
        "class_count":class_info['nc'],
        "class_name":class_info['names'],
        "images_total_count":len(images_manifest_df),
        "objects_total_count":int(images_manifest_df['num_objects'].sum()),
        "empty_image_label_count":int((images_manifest_df['num_objects']==0).sum()),
        "split_images":images_manifest_df['split'].value_counts().reindex(SPLITS).to_dict(),
        "max_count_class":max_count_class,
        "min_count_class":min_count_class,
        "imbalance":imbalance,
        "images_labels_pair_dict":images_labels_pair_df.to_dict(orient="records")
    }

    return data_information


if __name__=="__main__":
    print("=" * 100)
    print("ROD障碍物数据集(YOLO 室内/室外环境及街道景观障碍检测数据集)————数据收集过程")
    print("=" * 100)

    class_info=load_class_info()
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集类别信息")
    print("=" * 100)
    print(f"总类别数量:{class_info['nc']}")
    print(f"类别说明：{class_info['names']}")

    class_distribution_df,images_manifest_df,rename_map_df = load_metadata()
    images_labels_pair_df=check_image_label_pair()
    images_labels_pair_dict={"split":"划分","images_count":"该划分中的image文件数量","labels_count":"该划分中的label文件数量","only_images_count":"该划分中的只有image文件而无label文件的文件数量","only_labels_count":"该划分中的只有label文件而无image文件的文件数量","empty_label_count":"该划分中的label文件为空的文件数量"}

    print("\n")
    print("="*100)
    print("ROD障碍物数据集各个分割集合的图像与标注的配对统计情况")
    print("=" * 100)
    print(images_labels_pair_df.to_string())
    print(images_labels_pair_dict)

    distribution_label_total,manifest_label_total=label_count_check(class_distribution_df, images_manifest_df)
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集两个主表的标注数统计情况")
    print("=" * 100)
    print(f"images_manifest表标注总数: {manifest_label_total}")
    print(f"class_distribution标注总数: {distribution_label_total}")

    selected_label_parse=random_label_parse_check()
    selected_label_parse_dict={"file":"label文件地址","object_count":"该label文件标注的物品数","class_id":"该label文件标注的物品编号","bbox_count":"该label文件中标注为bbox格式的物品数","polygon_count":"该label文件中标注为polygon格式的物品数"}
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集label文件标注格式抽查")
    print("=" * 100)
    print(selected_label_parse.to_string(index=False))
    print(selected_label_parse_dict)

    data_information=get_data_core_information(class_distribution_df, images_manifest_df, images_labels_pair_df, class_info)
    data_information_dict={"dataset":"数据集名称","num_classes":"数据集中类别数","class_names":"数据集类别名称列表","num_images":"数据集中的图片数","num_objects":"数据集中的标注物体数","empty_label_images":"数据集中无标注图片数","split_images":"数据集各划分图片的相关信息","max_class":"数据集中数量最大的类别","min_class":"数据集中数量最少的类别","imbalance_ratio":"数据集类别的最大不平衡度","pairing_stat":"数据集的图片与标注配对情况"}
    print("\n")
    print("=" * 100)
    print("ROD障碍物数据集核心情况")
    print("=" * 100)
    print(json.dumps(data_information,ensure_ascii=False,indent=2))
    print(data_information_dict)




