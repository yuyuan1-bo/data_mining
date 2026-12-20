# ROD 障碍物检测数据集数据挖掘项目

> 《数据挖掘原理与实践》期末大作业 · 方向三（图片类型数据）  
> 数据集：ROD-Dataset（室内 / 室外环境及街道景观障碍物检测数据集）  
> 数据来源：<https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset>  
> 标注格式：YOLO v5/v8（图像 + `.txt` 标注）  

本项目以 ROD 障碍物检测数据集为对象，完整实现“数据收集 → 探索性分析 → 清洗预处理 → 分类 / 聚类 / 关联规则 / 异常检测”的数据挖掘流程。所有分析都围绕两个层次展开：

- **图像级（场景层）**：一张图视为一个样本，分析其整体场景标签、异常程度、类别共现结构；
- **目标级（物体层）**：一个标注框视为一个样本，分析障碍物类别与目标外观、位置、纹理之间的关系。

---

## 1. 项目简介

### 1.1 研究目标

1. 校验数据集完整性，明确图像、标注、类别之间的对应关系；
2. 通过 EDA 发现类别不平衡、分辨率差异、目标尺寸与位置分布、类别共现等问题；
3. 清洗标注、检测重复 / 近重复图像、量化长尾类别与类别共线关系；
4. 在统一数据口径下完成四类挖掘任务：
   - **分类**：异常二分类、场景多标签分类、目标级单标签分类（25 类与 7 类粗分）；
   - **聚类**：全局 HSV / HOG / 位置聚类以及 Person 类内 HOG 聚类；
   - **关联规则**：以图像为事务挖掘类别共现规则；
   - **异常检测**：IQR、孤立森林、DBSCAN 三方法投票识别异常图像；
5. 将所有中间表、可视化结果与摘要报告统一沉淀在 `output/` 目录，便于复现与答辩展示。

### 1.2 设计思路

- **层次化建模**：图像级任务回答“这张图里有什么 / 是否异常”，目标级任务回答“这个框里是什么”；
- **特征优于模型**：分类任务固定候选模型族，主要比较不同特征表示（统计特征 vs 手工视觉特征）带来的效果差异；
- **防泄漏**：标准化、PCA、阈值、模型结构等只在 `train` 上拟合；`valid` 用于选择模型 / 阈值；`test` 仅用于最终评估；
- **可追溯**：每张表、每张图、每个摘要都能回溯到对应脚本和参数。

---

## 2. 环境依赖与运行方式

### 2.1 依赖环境

仓库提供 `requirements.txt`，当前固定版本如下：

| 包 | 版本 | 用途 |
| --- | --- | --- |
| numpy | 2.4.6 | 数组与矩阵计算 |
| pandas | 3.0.3 | 表格读取、清洗、聚合与落盘 |
| PyYAML | 6.0.3 | 读取 `data.yaml` |
| opencv-python | 5.0.0.93 | 图像解码、裁剪、缩放、HSV / dHash |
| matplotlib | 3.11.0 | 绘图与中文显示 |
| seaborn | 0.13.2 | 统计图与热力图 |
| scipy | 1.18.0 | 卡方检验、层次聚类 |
| scikit-learn | 1.9.0 | 分类、聚类、降维、标准化与指标 |

此外，部分脚本还额外依赖：

| 包 | 使用位置 | 说明 |
| --- | --- | --- |
| `scikit-image` | `data_classification.py`、`data_clustering.py` | 提取 HOG / LBP 特征 |
| `joblib` | `data_classification.py` | 缓存视觉特征 |
| `networkx` | `data_association.py` | 绘制关联规则网络图；缺失时自动跳过该图 |

安装建议：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
pip install scikit-image joblib networkx
```

### 2.2 运行顺序

在项目根目录执行：

```bash
python scripts/data_collection.py
python scripts/data_eda.py
python scripts/data_preprocessing.py
python scripts/data_anomaly_detection.py
python scripts/data_classification.py
python scripts/data_clustering.py
python scripts/data_association.py
```

模块间依赖关系：

```text
data_collection.py
        ↓
data_eda.py ─────────→ data_preprocessing.py
                              │
              ┌───────────────┼────────────────┐
              ↓               ↓                ↓
  data_anomaly_detection.py  data_classification.py  data_association.py
              │               ↑
              └───────────────┘（异常标签供异常二分类使用）

data_clustering.py（依赖清洗后标注框表，独立产出裁剪图与聚类结果）
```

> 重要说明：  
> 1. `data_collection.py` 中的 `BASE_DIR` 当前指向 `D:/NCU/数据挖掘/期末大作业/archive/ROD-Dataset/dataset`，而仓库内实际数据位于 `CourseProjectforDataMining/data/archive/ROD-Dataset/dataset`。直接运行前请改为项目内路径。  
> 2. `data_eda.py` 与 `data_preprocessing.py` 中部分绘图 / 写表语句被注释，仓库中已保留历史运行结果；若需刷新产物，请取消对应注释。  
> 3. `data_clustering.py` 的 `__main__` 当前只执行“位置聚类”。HSV / HOG / Person 类内聚类及样本拼图代码均在文件中实现，按需取消注释即可复跑。  
> 4. `data_classification.py` 依赖 `异常检测结果表.csv`，因此应先运行异常检测模块。  
> 5. Windows 中文路径下 `cv2.imread` 可能返回 `None`，相关脚本统一使用 `np.fromfile + cv2.imdecode` 安全读图。

---

## 3. 数据集说明

### 3.1 数据来源与规模

| 项目 | 内容 |
| --- | --- |
| 数据集名称 | ROD-Dataset（Obstacle Detection Dataset） |
| 来源 | Kaggle，Abtin Zandi 发布 |
| 任务类型 | 目标检测（YOLO 格式） |
| 类别数 | 25 |
| 图像总数 | 24,326（train 19,186 / valid 3,511 / test 1,629） |
| 标注框总数 | 40,195（train 32,251 / valid 5,572 / test 2,372） |
| 空标注图像 | 99（train 83 / valid 11 / test 5） |
| 标注格式 | bbox 35,057 行；polygon 5,138 行（涉及 11 个类别） |
| 分辨率 | 526 种，640×640 约占 72.5% |
| 类别不平衡度 | 约 36.7 : 1（Person 8,962 vs Bicycle Rack 244） |

> 口径说明：**40,195 是标注框（目标）数，不是图像数**；图像数以 `images_manifest.csv` 为准。

### 3.2 原始数据目录结构

```text
data/archive/ROD-Dataset/dataset/
├── data.yaml                  # YOLO 配置：split 路径、nc=25、类别名列表
├── class_distribution.csv     # 类别 × split 的标注框数量统计（含 TOTAL 行）
├── images_manifest.csv        # 图像级清单，一张图一行
├── rename_map.csv             # 原始哈希文件名 → IMG_xxxxx 的映射
├── train/
│   ├── images/                # 19,186 张 .jpg
│   └── labels/                # 19,186 个 .txt
├── valid/
│   ├── images/                # 3,511 张
│   └── labels/
└── test/
    ├── images/                # 1,629 张
    └── labels/
```

### 3.3 类别定义

`data.yaml` 中 `names` 的下标即 `class_id`（0–24），是全部分析表的类别编号依据：

| ID | 类别 | ID | 类别 | ID | 类别 | ID | 类别 | ID | 类别 |
| ---: | --- | ---: | --- | ---: | --- | ---: | --- | ---: | --- |
| 0 | Bike | 5 | Traffic sign | 10 | Dog | 15 | Truck | 20 | Teraffic Barrel |
| 1 | Building | 6 | Electrical Pole | 11 | Manhole | 16 | Bus | 21 | Plant Pot |
| 2 | Car | 7 | Road | 12 | Tree | 17 | Bench | 22 | Electrical Box |
| 3 | Person | 8 | Motorcycle | 13 | Guard rail | 18 | Traffic Cone | 23 | Chair |
| 4 | Stairs | 9 | Dustbin | 14 | Pedestrian crosswalk | 19 | Fire hydrant | 24 | Bicycle Rack |

> `Teraffic Barrel` 为数据集原始拼写，项目中保持原样以与 `data.yaml` 对齐。

### 3.4 原始数据字段含义

#### `data.yaml`

| 字段 | 含义 |
| --- | --- |
| `train` / `val` / `test` | 三个 split 的图像目录路径 |
| `nc` | 类别数，固定为 25 |
| `names` | 25 个类别名，下标即 `class_id` |

#### `class_distribution.csv`

计数单位是**标注框数**。

| 字段 | 含义 |
| --- | --- |
| `class_id` | 类别编号 0–24；`TOTAL` 行为空 |
| `class_name` | 类别名，与 `data.yaml` 一致 |
| `train` / `valid` / `test` | 该类别在各 split 中的框数 |
| `total` | 三类合计；`TOTAL` 行为 40,195 |

#### `images_manifest.csv`

| 字段 | 含义 |
| --- | --- |
| `split` | `train` / `valid` / `test` |
| `image_filename` | 图像文件名，如 `IMG_00001.jpg` |
| `label_filename` | 对应标注文件名，如 `IMG_00001.txt` |
| `num_objects` | 该图标注框数量，0 表示空标注 |
| `classes_present` | 该图出现的类别 ID（去重，逗号分隔） |
| `class_names_present` | 与上列对应的类别名 |

#### `rename_map.csv`

| 字段 | 含义 |
| --- | --- |
| `split` | 所属划分 |
| `old_stem` | Roboflow 原始哈希文件名（不含扩展名） |
| `new_stem` | 统一命名后的主干名，如 `IMG_00001` |
| `image_ext` | 图像扩展名，通常为 `.jpg` |

#### `labels/*.txt`

每行一个目标，空格分隔：

| 格式 | 字段序列 | 说明 |
| --- | --- | --- |
| bbox | `class_id cx cy w h` | 5 个字段，坐标按宽高归一化到 [0,1] |
| polygon | `class_id x1 y1 x2 y2 ... xn yn` | `class_id` 后为偶数个归一化坐标；分析时转外接矩形 |

### 3.5 关键中间表字段含义

| 表 | 关键字段 | 含义 |
| --- | --- | --- |
| `图像标注框信息表.csv` | `split, image, class_id, cx, cy, w, h, format` | 目标级标注明细，polygon 已转外接矩形 |
| `清洗后图像标注框信息表.csv` | 上列 + `clipped, tiny_area, extreme_aspect, issue` | 增加越界、极小面积、极端长宽比标记 |
| `图像类别透视图.csv` | `split, image, class_0 ... class_24` | 24,326×25 的 0/1 出现矩阵；关联规则与场景多标签的输入 |
| `图像级特征表.csv` | `num_objects, n_classes, area_mean/max/std, cx/cy_mean/std, has_*` | 36 列图像级统计特征；`has_*` 去掉首列以避免共线 |
| `图像级特征表_标准化.csv` | 同上 | 数值列仅在 train 上拟合 z-score 后变换全量 |
| `异常检测结果表.csv` | `iqr_outlier_dims, iqr_anomaly, iforest_score, iforest_anomaly, dbscan_anomaly, vote_count, consensus_anomaly` | 三方法异常标记与多数投票结果 |
| `裁剪后图片信息表.csv` | `crop_name, class_id, split, image, index` | 64×64 补边裁剪图与原始框的映射 |
| `裁剪后无缩略图片信息表.csv` | 上列 + `crop_width, crop_height` | 原始尺寸裁剪图映射，小于 16×16 的框被跳过 |
| `聚类标签表.csv` | `crop_name / class_id / cx / cy, cluster_label` | 各聚类算法写回的簇编号，`-1` 表示噪声 |
| `关联规则表.csv` | `rule, support, confidence, lift, leverage, conviction, valid/test_confidence, stability` | 规则及跨 split 稳定性 |

---

## 4. 项目结构

```text
CourseProjectforDataMining/
├── data/
│   └── archive/ROD-Dataset/dataset/   # 原始数据（只读引用）
├── scripts/
│   ├── data_collection.py             # 模块1：数据收集与完整性校验
│   ├── data_eda.py                    # 模块2：探索性数据分析
│   ├── data_preprocessing.py          # 模块3：清洗与特征构造
│   ├── data_anomaly_detection.py      # 模块7：异常检测
│   ├── data_classification.py         # 模块4：分类
│   ├── data_clustering.py             # 模块5：聚类
│   └── data_association.py            # 模块6：关联规则
├── output/
│   ├── tables/                        # CSV / NPY 结果表与特征矩阵
│   ├── figures/                       # PNG 可视化结果
│   ├── summary/                       # JSON / Markdown 摘要报告
│   ├── features/                      # 视觉特征缓存（joblib）
│   ├── crops_images/                  # 64×64 补边裁剪图
│   └── cropping_without_padding/      # 原始尺寸裁剪图
├── main.py                            # PyCharm 示例脚本，非流水线入口
├── requirements.txt                   # 依赖清单
└── README.md                          # 本文件
```

> 分工截图中的 `0_data_collection.py`、`1_eda.py` 等为早期规划命名；仓库实际采用 `data_*.py` 命名，功能一一对应。

---

## 5. 模块设计与成员分工

| 成员 | 模块 | 实际脚本 | 主要职责 | 主要输出产物 |
| --- | --- | --- | --- | --- |
| 张严 | 模块 1 数据收集 | `scripts/data_collection.py` | 读取类别信息、校验图像/标注配对、交叉核对标注总数、抽样检查标注格式、输出核心信息 JSON | 终端打印的类别信息、配对统计、标注格式抽查、核心信息 JSON |
| 张严 | 模块 2 EDA | `scripts/data_eda.py` | 类别分布、分辨率、目标数、框尺寸、框位置、类别共现、split 一致性共 7 个维度分析 | `图像分辨率信息表.csv`、`图像标注框信息表.csv`、`每类图像标注框位置信息表.csv`、`类别共现频率信息表.csv` 及 17 张 EDA 图 |
| 喻子萱 | 模块 3 清洗预处理 | `scripts/data_preprocessing.py` | 配对校验、标注清洗、dHash 重复检测、长尾策略、类别共线分析、图像级特征与标准化 | 配对 / 清洗 / dHash / 重复 / 策略 / 共线 / 特征 / 标准化参数等表 |
| 吴玉瑾 | 模块 7 异常检测 | `scripts/data_anomaly_detection.py` | IQR、孤立森林、DBSCAN 三方法检测，train 拟合、valid/test 检测，多数投票 | `异常检测结果表.csv`、`异常检测方法汇总表.csv`、`IQR特征阈值表.csv`、4 张图、2 份摘要 |
| 喻子萱 | 模块 4 分类 | `scripts/data_classification.py` | 异常二分类、场景多标签、目标级 25 类 / 7 类单标签分类 | 验证集选择表、特征评估表、各类别指标表、混淆矩阵、ROC / PR / PCA / 阈值图、结果汇总表 |
| 陈语芬 | 模块 5 聚类 | `scripts/data_clustering.py` | 目标裁剪、HSV / HOG / 位置特征提取；K-Means / 层次 / DBSCAN 聚类与指标对比 | 裁剪图、裁剪映射表、特征矩阵、聚类标签表、算法对比表、树状图 / 散点图 / 簇样本拼图 |
| 胡雯 | 模块 6 关联规则 | `scripts/data_association.py` | 以图像为事务，train 上 Apriori 挖掘频繁项集与规则，valid/test 检验稳定性 | `频繁项集表.csv`、`关联规则表.csv`、支持度 / 散点 / 网络图、JSON + Markdown 摘要 |

### 5.1 数据收集与 EDA（张严）

- `data_collection.py` 不写表，只在终端输出：类别信息、各 split 配对统计、两表标注总数对比、20 个标注文件抽样解析结果、核心信息 JSON。
- `data_eda.py` 覆盖 7 个分析维度，并产出 EDA 阶段的基础表与图。`plot_class_distribution`、`plot_resolution` 等函数中的保存语句当前多为注释状态，仓库中保留已生成图。

### 5.2 清洗与预处理（喻子萱）

`data_preprocessing.py` 的主要处理：

1. **四态配对校验**：`ok / empty_label / missing_label / missing_image`；
2. **标注清洗**：删除空值、类别越界、宽高非正框；越界框裁剪并重算中心与宽高；极小框与极端长宽比框仅打标不删除；
3. **重复图像检测**：8×8 差分哈希（dHash64），统计重复组、同字节对、跨 split 对；
4. **长尾策略**：按类别框数给出合并候选 / 过采样或加权 / 不处理三档策略与 `weight_balanced`；
5. **类别共线分析**：300 个类别对的卡方、Cramér's V、互信息与 BH-FDR 校正；
6. **图像级特征构造**：目标数、面积、位置统计 + 24 列 `has_*` 类别存在性特征；
7. **标准化**：`StandardScaler` 仅在 train 上拟合，避免信息泄漏。

### 5.3 异常检测（吴玉瑾）

`data_anomaly_detection.py` 在 train 上拟合三类方法，再对 valid/test 检测：

| 方法 | 关键参数 | 判定逻辑 |
| --- | --- | --- |
| IQR | `k=1.5`，至少 2 维越界 | 各数值特征的 1.5 倍四分位区间；IQR≈0 时回退中位数 ± 3σ |
| Isolation Forest | `contamination=0.05`，200 棵树 | `predict == -1` 判异常 |
| DBSCAN | `eps=1.2`，`min_samples=5` | 到 train 核心样本最近距离 > eps 判异常 |
| 综合投票 | 至少 2 种方法判异常 | 生成 `consensus_anomaly` 伪标签 |

> `consensus_anomaly` 是三方法投票得到的**伪标签**，供后续异常二分类使用，并非人工标注的真实异常真值。

### 5.4 分类（喻子萱）

`data_classification.py` 包含三个任务：

| 任务 | 样本单位 | 标签 | 特征 | 模型 |
| --- | --- | --- | --- | --- |
| 异常图像二分类 | 图像 | `consensus_anomaly`（0/1） | 整图 HOG+HSV+LBP → PCA 200 | LR（C=0.1 / 1 / 10），valid 搜最优 F1 阈值 |
| 场景多标签 | 图像 | 25 类 0/1 向量 | 8 统计基线 vs 8 统计 + 整图视觉 PCA200 | `MultiOutputClassifier(RandomForestClassifier)` |
| 目标级单标签 | 标注框子图 | 25 类 / 7 类粗分 | 6 维几何特征 vs 视觉 PCA200 | `RandomForestClassifier` |

关键策略：

- 整图视觉特征：64×64 缩放后提取 HOG 1764 维 + HSV 48 维 + LBP 28 维，共 1840 维，PCA 降至 200 维；
- 目标级视觉特征：按归一化框坐标裁剪子图再提取上述特征；
- 目标级抽样仅作用于 train（每类最多 800 框），valid/test 保持官方全量；
- `select_by_valid()` 在 valid 上按主指标选候选模型，test 不参与选择；
- 分类特征显式剔除 `n_classes` 等由标签直接派生的字段，避免标签泄漏；
- 视觉特征缓存到 `output/features/*.joblib`，重复运行时直接读取。

输出图包括：异常任务阈值-F1 曲线与混淆矩阵；目标级 25 类 / 7 类的混淆矩阵、ROC、PR、PCA 二维散点；分类结果对比图。

### 5.5 聚类（陈语芬）

`data_clustering.py` 涵盖四组无监督实验：

| 实验 | 特征 | k | 算法 | 外部指标对照 |
| --- | --- | --- | --- | --- |
| 全局 HSV 聚类 | 48 维 HSV 直方图（Hellinger 变换） | 6 | K-Means / 层次 / DBSCAN | ARI、NMI |
| 全局 HOG 聚类 | 1764 维 HOG → StandardScaler → PCA 100 | 3 | 同上 | ARI、NMI |
| Person 类内 HOG 聚类 | 上述 HOG 空间中 `class_id=3` 子集 | 3 | 同上 | 类内无真实子类标签，仅看轮廓 / CH / 簇大小 |
| 全局位置聚类 | 归一化中心 `(cx, cy)` | 6 | 同上 | ARI、NMI |

辅助能力：k 值扫描（惯性 / 轮廓系数 / Calinski-Harabasz）、Ward 树状图、PCA 二维散点、簇大小分布、位置散点、Person 类内 5×5 样本拼图。

### 5.6 关联规则（胡雯）

`data_association.py` 将每张图视为一条事务，事务项为该图出现的类别：

- 仅在 train 上 Apriori 挖掘，min_support=0.002，max_itemsize=4；
- 规则筛选：confidence ≥ 0.30 且 lift > 1.0；
- valid/test 只做检验，不参与挖掘；要求前项出现 ≥5 次，并计算置信度漂移；
- 产出 `频繁项集表.csv`、`关联规则表.csv` 及 4 张图、2 份摘要。

---

## 6. 输出产物清单

当前仓库 `output/` 下已保留产物规模（文件数量可能随复跑变化）：

| 目录 | 内容 | 当前数量 |
| --- | --- | ---: |
| `output/tables/` | 结果 CSV 与 `.npy` 特征矩阵 | 57 个文件（其中 CSV 55 个） |
| `output/figures/` | PNG 可视化结果 | 70 张 |
| `output/summary/` | JSON / Markdown 摘要 | 5 个文件 |
| `output/features/` | 分类视觉特征缓存 | 2 个 `.joblib` |
| `output/crops_images/` | 64×64 补边裁剪图 | 37,057 张 |
| `output/cropping_without_padding/` | 原始尺寸裁剪图 | 36,245 张 |

### 6.1 output 目录结构（按模块）

```text
CourseProjectforDataMining/output/
├── tables/                                    # 57 项：CSV 结果表 + NPY 特征矩阵
│   ├── 【模块1 数据收集】图像_标注配对信息表.csv、class_distribution.csv、images_manifest.csv
│   ├── 【模块2 EDA】图像分辨率信息表.csv、图像标注框信息表.csv、
│   │        每类图像标注框位置信息表.csv、类别共现频率信息表.csv
│   ├── 【模块3 清洗预处理】清洗后图像标注框信息表.csv、图像的差分哈希信息表.csv、
│   │        重复图像信息表.csv、图像类别透视图.csv、图像级特征表.csv、
│   │        图像级特征表_标准化.csv、图像级特征标准化参数表.csv、
│   │        类别处理策略表.csv、类别共线分析表.csv、
│   │        裁剪后图片信息表.csv、裁剪后图片信息表加上hsv和hog特征行.csv、
│   │        裁剪后无缩略图片信息表.csv、裁剪后无缩略图片信息表加上hsv特征行.csv、
│   │        hog_features.npy、hsv_features.npy
│   ├── 【模块4 分类】分类结果汇总表.csv、目标级分类_验证集模型选择表.csv、
│   │        场景多标签_验证集模型选择表.csv / 特征评估表.csv / 各类别指标表.csv、
│   │        单标签分类(目标级25类)_特征评估表.csv / 各类别指标表.csv、
│   │        单标签分类(目标级7类粗分)_特征评估表.csv / 各类别指标表.csv、
│   │        单标签分类目标级25类视觉分类_特征重要性Top20.csv、
│   │        单标签分类目标级7类粗分视觉分类_特征重要性Top20.csv、
│   │        异常二分类_验证集模型选择表.csv / 评估表.csv / 特征权重系数表.csv
│   ├── 【模块5 聚类】全局HOG聚类算法对比表.csv、全局HSV聚类算法对比表.csv、
│   │        全局位置聚类算法对比表.csv、Person类内HOG聚类算法对比表.csv、
│   │        及 4 组(全局HOG/HSV/位置/Person类内HOG) × 3 算法(KMeans/层次/DBSCAN)标签表
│   ├── 【模块6 关联规则】频繁项集表.csv、关联规则表.csv、
│   │        图像事务规模统计表.csv、类别图像支持度表.csv
│   └── 【模块7 异常检测】异常检测结果表.csv、异常检测方法汇总表.csv、IQR特征阈值表.csv
│
├── figures/                                   # 70 张：PNG 可视化结果
│   ├── 【模块2 EDA·约17张】类别规模直方图/箱线图、分辨率分布占比图、图像宽高分布直方图、
│   │        标注框面积分布直方图、25×25类别共现支持度矩阵、框中心2D热力图、整体划分占比图等
│   ├── 【模块4 分类】分类结果对比.png、视觉特征macro_F1提升.png、
│   │        目标级25类/7类混淆矩阵、视觉分类 PCA/ROC/PR 曲线(各2张)、异常二分类_混淆矩阵.png
│   ├── 【模块5 聚类】全局HOG/HSV/位置、Person类内HOG 各 K值扫描曲线、层次树状图、
│   │        KMeans/层次/DBSCAN 的 PCA/位置散点图与簇大小分布、算法对比图
│   ├── 【模块6 关联规则】关联规则网络图.png、支持度-置信度散点图.png、
│   │        频繁项集支持度分布图.png、各类别图像支持度对比图.png
│   └── 【模块7 异常检测】IsolationForest异常评分分布.png、PCA二维投影异常分布.png、
│            各方法异常率分split对比.png、正常与异常图像特征对比.png、阈值-F1变化折线.png
│
├── summary/                                   # 5 份：JSON / Markdown 摘要报告
│   ├── 【模块6 关联规则】关联规则挖掘摘要.json、关联规则挖掘报告.md
│   └── 【模块7 异常检测】异常检测摘要.json、异常检测报告.md
│
├── features/                                  # 2 个：视觉特征缓存（joblib，约 178MB/个）
│   └── 【模块3/4】box_visual_features.joblib、scene_visual_features.joblib
│
├── crops_images/                              # 37,057 张 jpg：64×64 补边裁剪图（模块5 聚类输入）
└── cropping_without_padding/                  # 36,245 张 jpg：原始尺寸裁剪图（模块5 聚类输入）
```

> 图中文件按“谁产出归谁”的原则归入对应模块；部分表（如 `图像级特征表.csv`）由模块3产出、供模块4/7读取。裁剪图目录文件数量巨大，仅标注数量与用途，不逐张列出。

### 6.2 按模块归类的主要产物

| 模块 | 表（`output/tables/`） | 图（`output/figures/`） | 摘要（`output/summary/`） |
| --- | --- | --- | --- |
| EDA | 图像分辨率、标注框、位置分位数、类别共现 | 类别分布 / 分辨率 / 目标数 / 框尺寸 / 位置 / 共现，共 17 张 | — |
| 预处理 | 配对、清洗、dHash、重复、策略、共线、特征、标准化参数、裁剪映射、HSV/HOG 特征矩阵 | — | — |
| 异常检测 | `IQR特征阈值表.csv`、`异常检测结果表.csv`、`异常检测方法汇总表.csv` | 异常率对比、IF 评分分布、PCA 投影、特征对比 | `异常检测摘要.json`、`异常检测报告.md` |
| 分类 | 验证集选择、异常评估、场景评估、目标级评估、各类别指标、特征权重 / 重要性、汇总表 | 阈值-F1、混淆矩阵、ROC、PR、PCA 散点、结果对比 | — |
| 聚类 | 各算法标签表、算法对比表 | k 扫描、树状图、PCA 散点、簇大小、位置散点、样本拼图 | — |
| 关联规则 | 事务规模、类别支持度、频繁项集、关联规则 | 支持度对比、频繁项集分布、规则散点、规则网络图 | `关联规则挖掘摘要.json`、`关联规则挖掘报告.md` |

---

## 7. 当前结果摘要

以下数值来自仓库当前保留的 `output/tables/` 结果表，反映现有代码与产物的运行结果。

### 7.1 分类

| 任务 | 特征集 | 关键结果 |
| --- | --- | --- |
| 异常二分类 | 整图视觉 PCA200，LR-C0.1，阈值 0.7927 | valid F1=0.2706；test F1=0.2410，AUC=0.7608，accuracy=0.9227，balanced accuracy=0.6151 |
| 场景多标签 | 8 统计特征基线 | subset accuracy=0.2897，hamming loss=0.0434，macro F1=0.3299，micro F1=0.4142 |
| 场景多标签 | 8 统计 + 整图视觉 PCA200 | subset accuracy=0.3867，hamming loss=0.0265，macro F1=0.4236，micro F1=0.5570 |
| 目标级 25 类 | 6 维几何特征 | accuracy=0.4220，balanced accuracy=0.3730，macro F1=0.3440 |
| 目标级 25 类 | 视觉特征 PCA200 | accuracy=0.6927，balanced accuracy=0.6781，macro F1=0.6714 |
| 目标级 7 类粗分 | 6 维几何特征 | accuracy=0.5535，balanced accuracy=0.5132，macro F1=0.5274 |
| 目标级 7 类粗分 | 视觉特征 PCA200 | accuracy=0.6142，balanced accuracy=0.5621，macro F1=0.5866 |

结论要点：手工视觉特征相对统计 / 几何基线带来明显提升，说明类别规律主要体现在颜色、纹理与轮廓中；7 类粗分的类间区分度优于 25 类细类；异常二分类的 AUC 尚可但 F1 偏低，说明伪异常标签与外观仅有弱到中等相关性。

### 7.2 聚类

| 实验 | 表现较好的算法 | 轮廓系数 | ARI | 说明 |
| --- | --- | ---: | ---: | --- |
| 全局 HOG | K-Means / 层次聚类 | ≈0.187 | ≈0.09 | 形状纹理能形成弱到中等结构，但与真实类别不完全一致 |
| 全局 HSV | K-Means | ≈0.110 | ≈0.07 | 颜色单一维度区分能力有限 |
| Person 类内 HOG | K-Means | ≈0.214 | — | 类内存在可按外观继续划分的子结构 |
| 全局位置 | K-Means | ≈0.436 | ≈-0.01 | 位置空间簇结构明显，但基本不对应语义类别 |

### 7.3 关联规则

- 共挖掘 72 个频繁项集，其中长度 ≥2 的共现项集 47 个；
- 保留 84 条关联规则，最高 lift=79.94，最高 confidence=1.0；
- 在 valid/test 上稳定复现的规则 9 条，占 10.71%；
- 多类别图像仅 862 张（3.54%），因此规则支持度整体偏低，更适合描述场景组合而非直接用于决策。

### 7.4 异常检测

- 三方法投票共判定 1,460 张异常图像，整体异常率 6.00%；
- train：1,169 张（6.09%）；valid：219 张（6.24%）；test：72 张（4.42%）；
- 异常图像在目标数、类别数、位置方差等维度上显著偏离正常组均值。

---

## 8. 已知问题与使用注意

1. **重复图像与跨 split 泄漏**：dHash 检测到 1,776 个重复组、2,910 对重复图像，其中 490 对跨 split（涉及 327 组）。按官方 split 评估会偏乐观，严格实验应按哈希分组重划或使用去重数据。
2. **路径配置**：`data_collection.py` 的 `BASE_DIR` 需手动改为项目内数据路径；其他多数脚本使用项目根目录或 `__file__` 相对路径。
3. **注释中的落盘语句**：EDA 与预处理中部分 `savefig` / `to_csv` 被注释；仓库已有历史产物，若要完全复现请按注释逐项开启。
4. **requirements 不完整**：`scikit-image`、`joblib`、`networkx` 未写入 `requirements.txt`，需单独安装。
5. **异常标签来源**：`consensus_anomaly` 是无监督投票伪标签，异常二分类结果只能说明“外观特征与伪异常标记的相关性”，不能冒充真实异常检测真值评估。
6. **类别不平衡**：长尾类别与难类（如 Dustbin、Plant Pot、Bus 等）F1 较低，解释结果时应避免把 macro F1 的提升等同于所有类别都表现良好。
7. **聚类指标解读**：位置聚类的高轮廓系数只说明几何位置聚集，ARI 接近 0 表明与语义类别无关；关联规则反映共现而非因果。
8. **`main.py`**：仅为 PyCharm 示例脚本，不是项目运行入口。

---

## 9. 数据来源与参考

- 数据集主页：<https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset>
- YOLO 标注格式：<https://docs.ultralytics.com/>
- scikit-learn 官方文档：<https://scikit-learn.org/stable/>
- OpenCV 官方文档：<https://docs.opencv.org/>
- 数据仅用于课程学习与研究，版权归数据集发布者所有。
