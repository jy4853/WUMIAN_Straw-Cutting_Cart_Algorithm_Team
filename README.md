# 秸秆切割小车算法组

## wusitong 分支 · 秸秆分割与三区统计

轻量 U-Net 输出秸秆前景掩码及左、中、右三区占比，无法区分重叠的单根秸秆。实拍权重使用 0.40 阈值，原合成权重使用 0.50。

### 实拍照片实验

在仓库根目录运行。单图推理可使用自己的图片。复现实验需要原始 50 张照片，仓库只提供标记坐标、权重和逐图测试表。将命令中的“原图目录”替换为包含秸秆图片1.jpg 至秸秆图片50.jpg 的文件夹。

```bash
cd model
python -m pip install -r requirements.txt
python predict.py 图片.jpg --weights field.pt
python field.py masks
python field.py test --images 原图目录 --weights field.pt
python field.py train --images 原图目录
python field.py test --images 原图目录
python predict.py 原图目录 --weights field.pt --out results/field/predictions
python export_field.py 原图目录
```

**标注范围**　逐张查看照片，用线段标记可辨的干秆和背景（含土壤、暗隙及部分宽叶）。未标出的像素一律忽略。标注由 AI 辅助完成，未经独立人工复核。细碎枝叶和阴影边界可能有偏差。

- `field_strokes.txt` 每行以图片编号开头，竖线两侧分别是前景和背景。每段按 x1,y1,x2,y2 记录，原点在 300×300 图左上角。前景宽 3 像素，背景宽 5 像素。
- `field.py masks` 生成三值 PNG。255 为秸秆，0 为背景，128 为忽略。不要把三值图交给按非零判断前景的 `train.py`。
- `export_field.py` 将预览、原尺寸三值标注和模型补全的整图草稿分开保存到 `results/field/review`。预览中绿色为秆，红色为背景。草稿仅供修订，未用于训练或评分。

**划分与训练**　按编号和画面相似性分组。1–15、23–39 训练，16–22 验证，40–50 测试。重叠的 31、32 同属训练集。缺少采集地点信息，不能保证跨地块独立。脚本校验原图摘要，防止排序或重新压缩后与标注错配。

从 `synthetic.pt` 开始微调，使用 300×300 输入、96×96 随机裁剪、旋转、翻转与亮度增强。正负类分别计算平均二元交叉熵并求和。随机种子 42，AdamW 学习率 0.0008，批量大小 8，共 20 轮。以验证集平衡准确率选择轮次及阈值（0.20 至 0.80，步长 0.05）。第 18 轮最优，验证集平衡准确率 75.30%。重新训练写入 `results/field/field.pt`。

**留出测试**　两套权重均在 300×300 上统计 11 张照片的 15,016 个已标像素，约占测试画面的 1.52%。平衡准确率为前景召回率与背景召回率的均值。详见 [逐图统计](model/field_test.csv)。

| 权重 | 精确率 | 召回率 | IoU | 平衡准确率 |
| --- | ---: | ---: | ---: | ---: |
| 合成预训练 | 76.84% | 36.37% | 32.77% | 56.73% |
| 实拍微调 | 83.96% | 76.88% | 67.03% | 73.09% |

第 44 张背景误检明显，第 47 和 50 张漏检偏多。稀疏指标受选点影响，不能代替整图 IoU 或现场作业验证。需要在新地块补充完整标注和无秸秆负样本后再评估。

### 合成数据试跑

在仓库根目录执行以下命令。已用 Python 3.12 和 PyTorch 2.16 CPU 验证。

```bash
cd model
python -m pip install -r requirements.txt
python predict.py data/test/images/101.png --weights synthetic.pt
python train.py --test --weights synthetic.pt
```

把图片路径换成目录即可批量处理同级 JPG、JPEG、PNG，文件主名需唯一。输出在 `results/cnn/`，同名结果会覆盖。输入缩放至 320×192，二值掩码按最近邻还原到原图尺寸。以 101.png 为例：

- `101_mask.png` 中白色为预测秸秆，黑色为背景。
- `101_zones.csv` 按宽度切成左、中、右三块。每行的 fraction 是该区域内白色像素占比，范围为 0 到 1。

### 复现实验

```bash
python train.py --epochs 15
python train.py --test
python predict.py data/val/images
```

`network.py` 定义两次下采样和跳跃连接。`train.py` 使用 AdamW、二元交叉熵与 Dice 损失训练，随机种子 42，批量大小 8。按验证集 IoU 保存最佳参数到 `results/best.pt`。`predict.py` 默认加载该文件。仓库附带的 `synthetic.pt` 来自第 14 轮，便于直接复核。

| 方法 | 合成数据 | 精确率 | 召回率 | IoU |
| --- | --- | ---: | ---: | ---: |
| 颜色阈值 135 | 验证集 | 88.62% | 68.13% | 62.64% |
| 轻量 U-Net | 验证集 | 99.20% | 98.29% | 97.52% |
| 颜色阈值 135 | 测试集 | 88.92% | 74.28% | 67.99% |
| 轻量 U-Net | 测试集 | 99.91% | 97.70% | 97.62% |

合成数据指标按全图累计像素计算，与上面的实拍稀疏指标不可直接比较。

真实数据请按采集场景分组，避免相邻帧跨集合。每组使用 `train/val/test` 三个子目录，各含 `images` 与 `masks`，同名同尺寸 PNG 配对，灰度掩码中非零表示秸秆。用 `python train.py --data 路径` 重新训练，选定权重后用 `python train.py --data 路径 --test` 独立评估。

## 目录结构

```
model/
├── detect.py          # 颜色阈值基线
├── network.py         # 轻量 U-Net
├── train.py           # 数据读取、训练与评估
├── predict.py         # 单图和目录推理
├── synthetic.pt       # 合成数据训练权重
├── requirements.txt   # Python 依赖
├── data/
│   ├── train/         # 80 张图 + mask
│   ├── val/           # 20 张图 + mask
│   └── test/          # 20 张图 + mask
└── results/           # 运行 detect.py 后生成（已 gitignore）
```

## 当前进度

- **数据**：120 张 320×192 的**合成图**及二值 mask（只标秸秆棍，不标绿色圆点/黄色椭圆干扰物）
  - ⚠️ 目前全部是程序生成的模拟图，**不是真实秸秆照片**
- **基线 `model/detect.py`**：颜色阈值规则 `r>135 & g>125 & r>=g & g-b>45`，**不是训练出来的模型，没有用任何深度学习**
  - val（阈值 135）：Precision 0.886 / Recall 0.681 / IoU 0.626
  - test：Precision 0.889 / Recall 0.743 / IoU 0.680

### 基线的问题

1. 只看单像素颜色，暗色/绿色秸秆漏检，黄色椭圆干扰物误检
2. 合成图和实拍的光照、遮挡、复杂背景差距大，泛化不了
3. 没有任何可学习的特征，上限有限

## 后续真实场景验证（保留组内要求）

**用 YOLO 或其他深度学习模型，并且要识别真正的秸秆。**

1. **换真实数据**：采集/整理真实场景的秸秆照片（不同光照、角度、距离、遮挡），替换或补充现有合成数据。合成图可以继续用来预训练/调试，但最终指标必须在真实秸秆图上评估。
2. **重新标注**：分割任务需要像素级 mask，可用 LabelMe / CVAT / Roboflow 等工具；如果先做检测框，用 YOLO 格式的 txt 标注。
3. **选模型**（当前任务是像素级分割，不是画框）：
   - 分割：YOLOv8-seg / YOLO11-seg、U-Net、Mask R-CNN（输出 mask，和现有数据格式对应）
   - 注意普通 YOLO 只输出边界框，要分割掩码请用 `-seg` 版本
4. **训练与评估规范**：沿用现有划分——在 val 上调参/选模型，test 只做最终评估；指标沿用 Precision / Recall / IoU（mask），与基线对比；不要拿 test 调参。
5. **保持接口一致**：模型推理输出尽量对齐 `detect.py` 的单图模式（mask + 左/中/右三分区的前景占比），方便小车控制部分直接对接。

## 运行基线

依赖：Python 3、numpy、pandas、Pillow

```bash
cd model
python detect.py                     # 批量评估，结果写 results/summary.csv
python detect.py 路径/图片.png 135   # 单张推理，输出 mask 和左/中/右区域的秸秆占比
```
