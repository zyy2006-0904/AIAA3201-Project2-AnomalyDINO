# AIAA 3201 Project 2 中文说明

## 项目目标

面向工业产品少样本视觉异常检测：只提供 1/2/4/8 张无缺陷参考图，同时完成

1. 图像级 OK/NG 判断；
2. 像素级缺陷定位与热力图；
3. 模板差异基线、AnomalyDINO 官方复现和一个受控改进；
4. Image AUROC、448 像素 AUROC、AUPRO、种子稳定性和效率评估。

## 必选与可选范围

- 必选类别：`candle`、`capsules`、`cashew`、`chewinggum`、`fryum`、
  `pipe_fryum`，共 6 类；
- 可选扩展：`macaroni1`、`macaroni2`、`pcb1`、`pcb2`、`pcb3`、`pcb4`，
  扩展到完整 12 类；
- 参考图数量：1、2、4、8；
- 随机种子：0、1、2；
- Backbone：冻结的 DINOv2 ViT-S/14；
- 输入分辨率：448；
- 预处理：`agnostic`；
- 主指标：Image AUROC；
- 定位指标：448 像素 AUROC；
- 可选定位指标：0.30 FPR 限制下的 AUPRO。

## 数据与防泄漏

- 原始 VisA 数据保持只读，通过符号链接构造 `VisA_pytorch/1cls`；
- 每个类别按文件名排序的前 20 张正常训练图只用于阈值校准；
- 这 20 张图从所有 few-shot 参考池中排除；
- 模板基线、AnomalyDINO、多层融合和背景抑制共享相同参考图；
- 测试标签只用于最终指标计算，不参与参考选择、阈值或模型选择。

## 方法

### 1. 模板差异基线

- 图像统一缩放到 448×448；
- 计算 RGB、灰度、梯度幅度和 Gaussian SSIM 四类差异；
- 每个模板内部先做四通道逐像素最大值；
- 主方法 `global` 选择整体平均差异最小的一张模板，符合项目书“closest template”；
- 逐像素多模板最小值 `per_pixel` 仅作为消融，不作为主方法；
- 使用高斯平滑和 3×3 形态学清理；
- 图像分数使用清理后差异图的 99.5 分位数；
- OK/NG 阈值使用 20 张校准正常图分数的 95 分位数。

### 2. AnomalyDINO 复现

- DINOv2 ViT-S/14 提取 patch token；
- 每张参考图使用 8 个旋转增强；
- L2 归一化 patch 特征并构建正常记忆库；
- PCA 前景遮罩用于抑制测试图和参考图中的背景 patch；
- 每个测试 patch 执行 1-NN 余弦距离检索；
- 图像分数为异常图中最高 1% patch 距离的均值。

### 3. 改进与对照

主改进是多层特征融合：

- 同时提取 Transformer block 9 和 11 的 patch token；
- 两层分别 L2 归一化后求平均；
- 融合特征再次归一化，并沿用相同记忆库、检索、遮罩和评分流程。

附加对照是参考图背景抑制：

- 在构建参考记忆库时也应用 PCA 前景遮罩；
- 该变体在 Image AUROC 上稳定下降，作为负结果保留并分析。

## 评价口径

- 所有方法在完整 448×448 帧上评价，不使用 border crop；
- AnomalyDINO 的 patch 图被线性放大到 448；
- 每个类别先计算指标，再对类别等权平均；
- 三个种子使用样本标准差 `ddof=1`；
- Pixel AUROC 使用 65,536 档单调秩直方图，与精确 sklearn AUROC 的误差小于 `10^-3`；
- AUPRO 使用 8 连通真值区域、逐区域重叠和 0.30 FPR 积分上限。

## 当前结果

六个必选类别的 Image AUROC：

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| 模板差异 | 56.4 | 57.6 | 58.2 | 60.7 |
| AnomalyDINO | 94.6 | 95.3 | 96.2 | 96.6 |
| 多层融合 | 95.0 | 95.7 | 96.6 | 97.0 |
| 参考图背景抑制 | 93.5 | 94.3 | 95.8 | 96.4 |

完整 12 类的 Image AUROC：

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| 模板差异 | 56.2 | 57.7 | 58.0 | 59.8 |
| AnomalyDINO | 88.2 | 90.6 | 92.2 | 93.0 |
| 多层融合 | 88.8 | 90.9 | 92.7 | 93.4 |
| 参考图背景抑制 | 87.0 | 89.6 | 91.7 | 92.6 |

多层融合在 Image AUROC 上平均提升约 0.5 点，在 AUPRO 上提升约 0.6–0.7 点。
背景抑制在 Image AUROC 上下降约 0.4–1.2 点，不作为最终改进方案。

## 结果审核

运行：

```bash
python scripts/audit_results.py
```

该脚本会独立复算 12 类和 6 类 Image AUROC，并检查：

- 三种 AnomalyDINO 变体是否使用相同参考图；
- 参考图是否与 20 张校准图重叠；
- 每个测量 CSV 的类别和样本数量；
- 复算结果是否与聚合摘要一致。

Pixel AUROC 和 AUPRO 的逐类别、聚合结果已提交；完整异常图体积较大，不放入 Git。

## 交付

- `project_pipeline/`：模板基线、指标和可选 Autoencoder；
- `code/AnomalyDINO/`：官方代码及课程协议补丁；
- `scripts/`：数据准备、实验、重评分、审核和报告生成；
- `results/`：聚合指标与 12 类参考/图像分数原始记录；
- `artifacts/`：定性结果、失败案例和 Demo；
- `report/`：最终 PDF、LaTeX 源码、表格和图像；
- `anomaly_demo.zip`：演示视频与代表性输出；
- `report_overleaf.zip`：可直接上传 Overleaf 的报告工程。
