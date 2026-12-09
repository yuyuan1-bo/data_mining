# ROD 障碍物检测数据集数据挖掘

> 《数据挖掘原理与实践》期末大作业 · 方向三（高难度：图片类型数据）
> 数据集：YOLO 室内/室外环境及街道景观障碍检测数据集（ROD-Dataset）
> 数据来源：<https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset>
> 当前进度：数据收集、EDA、数据清洗与预处理已完成；分类、聚类、关联规则、异常检测四个模块待实现。

---

## 1. 项目简介

本项目以 ROD 障碍物检测数据集为对象，完成从数据获取、探索性分析、清洗预处理到分类、聚类、关联规则挖掘的完整数据挖掘流程。数据为 YOLO 格式的目标检测数据（图像 + 标注文件），因此所有分析方法都围绕"目标级标注"和"图像级场景"两个层次展开。

主要工作：

1. 校验数据集完整性（图像/标注配对、标注格式、类别分布）；
2. 完成 7 个维度的 EDA（类别、分辨率、目标数、框尺寸、框位置、类别共现、split 一致性）；
3. 完成标注清洗、重复图像检测、长尾策略、类别共线分析、图像级特征构造；
4. 输出 14 张统计表与 17 张分析图，作为后续建模的输入。

---

## 2. 数据集说明

### 2.1 数据来源与规模

| 项目         | 内容                                                        |
| ------------ | ----------------------------------------------------------- |
| 数据集名称   | ROD-Dataset（Obstacle Detection Dataset）                   |
| 任务类型     | 目标检测（YOLO v5/v8 标注格式）                             |
| 类别数       | 25                                                          |
| 图像总数     | 24,326（train 19,186 / valid 3,511 / test 1,629）           |
| 标注框总数   | 40,195（train 32,251 / valid 5,572 / test 2,372）           |
| 空标注图像   | 99（train 83 / valid 11 / test 5）                          |
| 类别不平衡度 | 36.7 : 1（Person 8,962 vs Bicycle Rack 244）                |
| 图像分辨率   | 526 种，640×640 约占 72.5%                                  |
| 标注格式     | bbox 35,057 行 + polygon 5,138 行（polygon 涉及 11 个类别） |

> 注意口径：**40,195 是标注框（目标）数，不是图像数**；图像数为 24,326。

### 2.2 原始数据目录结构

```
data/archive/ROD-Dataset/dataset/
├── data.yaml                  # YOLO 配置：split 路径、nc=25、类别名列表
├── class_distribution.csv     # 类别 × split 的标注框数量统计（含 TOTAL 行）
├── images_manifest.csv        # 图像级清单（每张图一行）
├── rename_map.csv             # 原始哈希文件名 → 统一命名（IMG_xxxxx）的映射
├── train/
│   ├── images/                # 19,186 张 .jpg
│   └── labels/                # 19,186 个 .txt（与图像同名）
├── valid/
│   ├── images/                # 3,511 张
│   └── labels/
└── test/
    ├── images/                # 1,629 张
    └── labels/
```

### 2.3 数据表与字段

#### 2.3.1 `data.yaml`

YOLO 训练配置，定义三个 split 的图像目录、类别数 `nc: 25` 与 25 个类别名。`names` 的下标即 `class_id`（0–24），是所有表中类别编号的唯一权威来源。

#### 2.3.2 `class_distribution.csv`（26 行）

类别级统计，**计数单位是标注框数**。

| 字段                       | 类型 | 说明                                   |
| -------------------------- | ---- | -------------------------------------- |
| `class_id`                 | int  | 类别编号 0–24；`TOTAL` 汇总行为空      |
| `class_name`               | str  | 类别名，与 `data.yaml` 的 `names` 对应 |
| `train` / `valid` / `test` | int  | 该类别在各 split 中的标注框数          |
| `total`                    | int  | 三类合计；`TOTAL` 行为 40,195          |

#### 2.3.3 `images_manifest.csv`（24,326 行）

图像级清单，一行对应一张图。

| 字段                  | 类型 | 说明                                                                       |
| --------------------- | ---- | -------------------------------------------------------------------------- |
| `split`               | str  | `train` / `valid` / `test`                                                 |
| `image_filename`      | str  | 图像文件名，如 `IMG_00001.jpg`                                             |
| `label_filename`      | str  | 标注文件名，如 `IMG_00001.txt`                                             |
| `num_objects`         | int  | 该图标注框数量，0 表示空标注                                               |
| `classes_present`     | str  | 该图出现的类别 ID（去重），多类别时逗号分隔并被 CSV 引号包裹，如 `"12,13"` |
| `class_names_present` | str  | 与 `classes_present` 对应的类别名，如 `"Tree,Guard rail"`                  |

#### 2.3.4 `rename_map.csv`（24,326 行）

原始数据由 Roboflow 导出，文件名为哈希串；该表记录重命名前后关系。

| 字段        | 类型 | 说明                               |
| ----------- | ---- | ---------------------------------- |
| `split`     | str  | 所属划分                           |
| `old_stem`  | str  | 原始文件名（不含扩展名）           |
| `new_stem`  | str  | 统一命名后的主干名，如 `IMG_00001` |
| `image_ext` | str  | 图像扩展名（`.jpg`）               |

#### 2.3.5 标注文件 `labels/*.txt`

每行一个目标，空格分隔，支持两种格式：

| 格式    | 字段序列                         | 说明                                          |
| ------- | -------------------------------- | --------------------------------------------- |
| bbox    | `class_id cx cy w h`             | 共 5 个字段，坐标均已按图像宽高归一化到 [0,1] |
| polygon | `class_id x1 y1 x2 y2 ... xn yn` | `class_id` 后为偶数个（≥6）归一化坐标         |

解析规则：按除 `class_id` 外的字段数判定——4 个为 bbox，偶数且 ≥6 为 polygon。polygon 需转为外接矩形后再参与尺寸/位置统计：`xmin=min(x)`、`xmax=max(x)`、`y=...`，`cx=(xmin+xmax)/2`、`w=xmax-xmin`。

### 2.4 文件对应关系

```
rename_map.old_stem ──(重命名)──> new_stem = IMG_xxxxx
                                        │
images/IMG_xxxxx.jpg  <── 同 stem ──>  labels/IMG_xxxxx.txt
        │                                   │
        └── images_manifest.image_filename  └── images_manifest.label_filename
                            │
                            └── classes_present / class_names_present（由标注聚合）

data.yaml.names[class_id] ──> class_distribution.class_name ──> 各分析表中的类别名
```

约定：

- 图像与标注**按文件主干名（stem）一一配对**，扩展名不同；
- `output/tables/图像标注框信息表.csv` 的 `image` 字段存的是**不含扩展名的主干名**，与 `images_manifest` 联表时需 `Path(image_filename).stem`；
- 所有坐标均为归一化值，与图像分辨率无关；像素级换算需借助 `图像分辨率信息表.csv` 的 `height/width`。

---

## 3. 代码结构

```
CourseProjectforDataMining/
├── data/
│   └── archive/ROD-Dataset/dataset/     # 原始数据（只读）
├── scripts/
│   ├── data_collection.py               # 数据收集与完整性核查
│   ├── data_eda.py                      # 探索性数据分析（7 个维度）
│   ├── data_preprocessing.py            # 清洗与预处理（12 个函数）
│   ├── data_classification.py           # 分类（待实现，当前为空）
│   ├── data_clustering.py               # 聚类（待实现，当前为空）
│   ├── data_association.py              # 关联规则（待实现，当前为空）
│   └── data_anomaly_detection.py        # 异常检测（待实现，当前为空）
├── output/
│   ├── tables/                          # 14 张统计结果表（CSV）
│   ├── figures/                         # 17 张分析图（PNG）
│   └── summary/                         # 预留：汇总报告目录（当前为空）
├── main.py                              # PyCharm 默认模板，暂未接入流水线
├── requirements.txt                     # 依赖清单
└── README.md
```

运行顺序：`data_collection.py` → `data_eda.py` → `data_preprocessing.py`。后两步依赖前一步生成的 CSV。

---

## 4. 依赖环境

**Python 3.14.6**（Windows），依赖见 [requirements.txt](requirements.txt)：

| 包            | 版本     | 用途                         |
| ------------- | -------- | ---------------------------- |
| numpy         | 2.4.6    | 数值计算、数组运算           |
| pandas        | 3.0.3    | 表格读取、分组聚合、结果落盘 |
| PyYAML        | 6.0.3    | 读取 `data.yaml` 的类别信息  |
| opencv-python | 5.0.0.93 | 图像解码、缩放、差分哈希     |
| matplotlib    | 3.11.0   | 绘图与中文字体配置           |
| seaborn       | 0.13.2   | 统计图（条形、箱线、热力图） |
| scipy         | 1.18.0   | 卡方检验                     |
| scikit-learn  | 1.9.0    | 互信息、StandardScaler       |

标准库：`pathlib`、`json`、`random`、`warnings`、`datetime`、`math`。

后续模块如采用方案中的扩展算法，还需额外安装（当前环境未装）：`xgboost`（分类对比）、`mlxtend`（Apriori/FP-Growth）、`torch`/`torchvision`（ResNet50/CLIP 深度特征）。`networkx` 已可用（关联规则网络图）。

安装：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> 当前仓库内 `.venv` 仅有 pip/setuptools，尚未安装上述依赖，运行前需执行一次安装。

---

## 5. 现有代码说明

### 5.1 `scripts/data_collection.py`

**职责**：读取数据集元信息，核查图像与标注的配对完整性，输出数据概况。

| 函数                                      | 作用                                                          | 输入                 | 输出                                                           |
| ----------------------------------------- | ------------------------------------------------------------- | -------------------- | -------------------------------------------------------------- |
| `load_class_info()`                       | 读取 `data.yaml`                                              | `BASE_DIR/data.yaml` | dict（`nc`、`names`）                                          |
| `load_metadata()`                         | 读取三张元数据表                                              | 三个 CSV 路径        | `class_distribution_df`、`images_manifest_df`、`rename_map_df` |
| `split_image_label(split)`                | 枚举某 split 下的图像与标注文件                               | split 名             | 两个 `{stem: Path}` 字典                                       |
| `check_image_label_pair()`                | 统计各 split 的图像数、标注数、只有图像/只有标注、空标注数    | 文件系统             | DataFrame                                                      |
| `label_count_check(...)`                  | 交叉校验 `class_distribution` 与 `images_manifest` 的标注总数 | 两个 DataFrame       | 两个整数                                                       |
| `parse_label(path)`                       | 解析单个标注文件，按字段数判定 `bbox`/`polygon`               | 标注文件路径         | `[{class_id, format}]`                                         |
| `random_label_parse_check(n=20, seed=20)` | 随机抽样标注文件做格式抽查                                    | 抽样数与随机种子     | DataFrame                                                      |
| `get_data_core_information(...)`          | 汇总类别数、图像数、目标数、空标注数、split 分布、不平衡度    | 上述结果             | dict + 打印 JSON                                               |

`__main__` 依次打印：类别信息、配对统计、两表标注总数对比、格式抽查、核心信息 JSON。

### 5.2 `scripts/data_eda.py`

**职责**：完成 7 个维度的探索性分析并落盘图表。绘图前统一设置中文字体（须在 `sns.set_style` 之后设置，否则会被覆盖）。

| 函数                                    | 作用                                                                         | 主要输出                                |
| --------------------------------------- | ---------------------------------------------------------------------------- | --------------------------------------- |
| `plot_class_distribution(...)`          | 整体划分占比、25 类框数条形图、长尾直方图、类别规模箱线图、各 split 框数占比 | 5 张图                                  |
| `imread_unicode(path)`                  | 中文路径安全读图：`np.fromfile` + `cv2.imdecode`                             | BGR 数组                                |
| `collect_images_resolution(cache=True)` | 遍历全部图像读取 `height/width/channels`，带缓存                             | `图像分辨率信息表.csv`                  |
| `plot_resolution(...)`                  | 高度/宽度直方图、分辨率散点图、分辨率占比                                    | 4 张图                                  |
| `parse_label_file(path)`                | 逐行解析 bbox/polygon，polygon 转外接矩形                                    | `[{class_id, cx, cy, w, h, format}]`    |
| `load_all_labels()`                     | 遍历三个 split 解析全部标注                                                  | `图像标注框信息表.csv`（40,195 行）     |
| `plot_object_count(...)`                | 单图目标数量分布，并校验 manifest 与标注行数一致                             | 1 张图                                  |
| `plot_label_box_size(...)`              | 框宽-高散点、按类面积小提琴图、面积总体直方图                                | 3 张图                                  |
| `hist2d(class_position)`                | 计算 2D 直方图矩阵                                                           | 矩阵                                    |
| `plot_label_box_position(...)`          | 全体/分类型中心位置热力图，并输出位置分位数表                                | 2 张图 + `每类图像标注框位置信息表.csv` |
| `plot_class_cooccurrence(...)`          | 25×25 共现支持度矩阵、共现类别对条形图                                       | 2 张图 + `类别共现频率信息表.csv`       |
| `check_split_consistency(...)`          | 三类框数占比堆叠图 + 卡方检验 + Cramér's V                                   | 1 张图                                  |

`__main__` 按上述顺序执行，并通过缓存避免重复读取 2 万余张图像的解码开销。

### 5.3 `scripts/data_preprocessing.py`

**职责**：清洗标注、检测重复图像、量化长尾与类别关联、构造图像级特征。阈值集中在文件头（`MIN_BOX_AREA=1e-3`、`MAX_ASPECT=20`、`MIN_EXPECTED=5`、`TAIL_MERGE=300`、`TAIL_WEIGHT=1000`）。

| 函数                                                             | 作用                                                                                            | 主要输出                                                |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| `build_pairing_table()`                                          | 四态校验：`ok / empty_label / missing_label / missing_image`                                    | `图像_标注配对信息表.csv`                               |
| `clean_label_box(labels_box_information)`                        | 删除空值/类别越界/零宽高；越界框裁剪并重算；打标 `clipped / tiny_area / extreme_aspect / issue` | `清洗后图像标注框信息表.csv`                            |
| `image_read_unicode(path)`                                       | 中文路径安全读图                                                                                | BGR 数组                                                |
| `dhash64(image)`                                                 | 8×8 差分感知哈希（64 位）                                                                       | int                                                     |
| `compute_hash_table()`                                           | 全量计算图像指纹，带缓存                                                                        | `图像的差分哈希信息表.csv`                              |
| `detect_duplication_images(hash_df)`                             | 按 dHash 分组展开两两成对，标记同字节与跨 split                                                 | `重复图像信息表.csv`                                    |
| `class_handle_strategy(class_distribution)`                      | 长尾分层策略与 `weight_balanced` 权重                                                           | `类别处理策略表.csv`                                    |
| `build_presence_matrix(labels_parse_df, images_images_manifest)` | 构建 24,326×25 的图像-类别 0/1 矩阵                                                             | `图像类别透视图.csv`                                    |
| `benjamini_hochberg(p_values)`                                   | BH-FDR 多重检验校正                                                                             | q 值数组                                                |
| `analyze_class_collinearity(...)`                                | 300 个类别对的 2×2 卡方、Cramér's V、互信息、q 值                                               | `类别共线分析表.csv`                                    |
| `build_image_feature_table(...)`                                 | 目标数、类别数、面积/位置统计 + 24 列 `has_*`（drop_first）                                     | `图像级特征表.csv`（24,326×36）                         |
| `fit_train_scaler(feature_df)`                                   | 仅在 train 上拟合 StandardScaler 并变换全量                                                     | `图像级特征表_标准化.csv`、`图像级特征标准化参数表.csv` |

> 说明：脚本中多数 `to_csv` 语句默认被注释，`output/tables` 下对应 CSV 为已生成版本；若需重跑刷新，取消相应注释即可。`fit_train_scaler` 的两处写盘为开启状态。

### 5.4 待实现模块

| 文件                        | 规划内容                                                    | 依赖                           |
| --------------------------- | ----------------------------------------------------------- | ------------------------------ |
| `data_classification.py`    | 25 类子图分类 / 场景多标签分类 / 粗分类，多分类器对比       | `图像级特征表.csv`、标注裁剪   |
| `data_clustering.py`        | 外观聚类（HOG/深度特征）与位置聚类（K-Means、DBSCAN、层次） | `图像级特征表.csv`             |
| `data_association.py`       | 将每张图视为事务，Apriori/FP-Growth 挖掘类别共现规则        | `图像类别透视图.csv`           |
| `data_anomaly_detection.py` | IQR 阈值法、Isolation Forest、DBSCAN 离群点                 | `图像级特征表.csv`、清洗打标列 |

---

## 6. 输出产物

### 6.1 统计表（`output/tables/`，14 张）

| 文件                           | 行数   | 说明                                          |
| ------------------------------ | ------ | --------------------------------------------- |
| `图像_标注配对信息表.csv`      | 24,326 | 每张图的配对状态                              |
| `图像分辨率信息表.csv`         | 24,326 | 高、宽、通道数、宽高比                        |
| `图像标注框信息表.csv`         | 40,195 | 目标级标注（含 polygon 转 bbox）              |
| `每类图像标注框位置信息表.csv` | 25     | 各类中心位置 p10/p50/p90                      |
| `类别共现频率信息表.csv`       | 45     | 类别对共现次数与支持度                        |
| `清洗后图像标注框信息表.csv`   | 40,195 | 增加 `clipped/tiny_area/extreme_aspect/issue` |
| `图像的差分哈希信息表.csv`     | 24,326 | `dhash64` 与文件字节数                        |
| `重复图像信息表.csv`           | 2,910  | 重复对、同字节、跨 split 标记                 |
| `类别处理策略表.csv`           | 25     | 长尾策略与 balanced 权重                      |
| `图像类别透视图.csv`           | 24,326 | 25 列 0/1 出现矩阵                            |
| `类别共线分析表.csv`           | 300    | 卡方、Cramér's V、MI、q 值                    |
| `图像级特征表.csv`             | 24,326 | 36 列图像级特征与 `has_*`                     |
| `图像级特征表_标准化.csv`      | 24,326 | 数值列 z-score 后结果                         |
| `图像级特征标准化参数表.csv`   | 9      | 每个数值列的均值与标准差                      |

### 6.2 分析图（`output/figures/`，17 张）

- 类别分布（5）：整体划分占比、25 类框数条形、长尾直方图、类别规模箱线、各 split 框数占比；
- 图像分辨率（4）：高度直方图、宽度直方图、分辨率散点、分辨率占比；
- 目标数量（1）：单图目标数量分布；
- 框尺寸（3）：宽-高散点、按类面积小提琴、面积总体直方图；
- 框位置（2）：全体中心位置 2D 热力图、分类型中心位置 2D 热力图；
- 类别共现（2）：25×25 支持度矩阵、共现类别对条形图。

### 6.3 汇总报告（`output/summary/`）

预留目录，当前为空；后续用于存放清洗与建模阶段的 JSON/Markdown 汇总。

---

## 7. 运行方式

```bash
# 1. 安装依赖
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. 按顺序执行，执行之前可以改一下路径
python scripts/data_collection.py
python scripts/data_eda.py
python scripts/data_preprocessing.py
```

注意：

- `data_collection.py` 中的 `BASE_DIR` 仍指向数据集解压时的旧路径 `D:/NCU/数据挖掘/期末大作业/archive/ROD-Dataset/dataset`，与仓库内 `data/archive/...` 不一致，直接运行前需改为项目内路径（或保持原目录存在）。`data_eda.py`、`data_preprocessing.py` 已使用项目内路径。
- `data_eda.py` 首次运行会解码全部 24,326 张图像并缓存分辨率表，后续运行直接读缓存。
- Windows 中文路径下 `cv2.imread` 可能返回 `None`，因此统一使用 `np.fromfile + cv2.imdecode`。

---

## 8. 已知问题与使用注意

1. **口径**：`class_distribution.csv` 与 `图像标注框信息表.csv` 的单位是标注框，不是图像；图像数以 `images_manifest.csv` 为准。
2. **重复与泄漏**：检测到 1,776 组、2,910 对重复图像，其中 490 对跨 split（涉及 327 组）。直接按官方 split 训练/评估会高估性能，建模时应按 `dhash64` 分组划分或剔除跨 split 组。
3. **空标注**：99 张图像标注文件为空，在 YOLO 语义下等价于纯背景负样本，清洗阶段保留而非删除。
4. **越界框**：3,138 个框四边越界，但最大越界幅度约 0.0005，属于贴边/舍入误差，裁剪后可忽略；不宜当作脏数据删除。
5. **小目标**：405 个框归一化面积小于 1e-3，直接删除会加剧长尾，清洗阶段仅打标。
6. **类别关联的解读**：类别共现受标注规范影响（如 Car 图中通常不再标 Manhole），卡方显著不等于因果；n=24,326 时几乎所有类别对都会显著，需结合 Cramér's V 判断强弱。
7. **环境**：项目使用 Python 3.14.6；若改用 3.10–3.12，`pandas 3.x` 等版本需相应调整。深度特征方案依赖 `torch`，需先确认 Python 3.14 是否有可用轮子。

---

## 9. 数据来源与参考

- 数据集主页：<https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset>
- YOLO 标注格式说明：Ultralytics YOLO Docs，<https://docs.ultralytics.com/>
- 统计方法：scipy `chi2_contingency`、scikit-learn `mutual_info_score` / `StandardScaler` 官方文档
- 数据仅用于课程学习与研究，版权归数据集发布者所有。
