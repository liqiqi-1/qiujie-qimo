# 目标检测综合实验

本目录按实验报告的 1.5.1、1.5.2、1.6.1、1.6.2 和 1.6.3 组织。主对比结果包含四个模型。

| 类型 | 模型 | 用途 |
| --- | --- | --- |
| 主模型 | Faster R-CNN | 两阶段基线 |
| 主模型 | YOLOv3 | 一阶段基线和网络改进的对标网络 |
| 主模型 | YOLOv3 + CBAM | 在 YOLOv3 三个检测尺度前加入 CBAM |
| 主模型 | RT-DETR-L | 先进模型 |
| 消融 | YOLOv3 + 单尺度 CBAM | 只在最高分辨率检测尺度加入 CBAM |
| 消融 | YOLOv3 基础、几何、Mosaic | 数据增强控制变量 |

## 已检查的数据

data 中的 1,429 张图像和 2,856 个框均有对应标注。当前划分包含 996 张训练图、217 张验证图和 216 张测试图，三个集合都覆盖 10 个类别。图片尺寸均为 640×640，标注坐标在 YOLO 规范范围内。按文件名推断的采集组、图片文件和 SHA-256 内容没有跨集合重复。

训练和最终测试均使用 划分后数据集/dataset.yaml。原始 data 保留作为数据来源。

## 环境

使用项目已经验证过的解释器。

    $python = 'E:\anacada\envs\demo\python.exe'
    Set-Location 'D:\Desktop\飞书文档\邱杰期末作业'
    & $python -B -c "import torch, torchvision, ultralytics, onnxruntime; print(torch.__version__, torchvision.__version__, ultralytics.__version__, onnxruntime.get_available_providers())"

## 训练顺序

训练结果会写入 训练结果。脚本遇到同名目录会停止，避免覆盖已有检查点。

### 1. Faster R-CNN

    & $python '训练_FasterRCNN.py' --epochs 35 --batch 2 --name 'Faster R-CNN' --device cuda:0

输出 训练结果/Faster R-CNN/best.pt 和 last.pt。

### 2. YOLOv3 主模型

<span style="color: purple"><del>& $python '训练_YOLOv3.py' --variant baseline --augmentation mosaic --weights 'yolov3.pt' --epochs 50 --batch 4 --name 'YOLOv3基准模型' --device 0</del> 在 PyCharm 中直接运行 `训练_YOLOv3.py`，默认训练 YOLOv3 基线。</span>

输出 训练结果/YOLOv3基准模型/weights/best.pt。

### 3. YOLOv3 网络改进模型

<span style="color: purple"><del>& $python '训练_YOLOv3.py' --variant cbam --augmentation mosaic --weights 'yolov3.pt' --epochs 50 --batch 4 --name 'YOLOv3_CBAM改进模型' --device 0</del> 在 PyCharm 中直接运行 `训练_YOLOv3_CBAM.py`，默认训练 CBAM 改进模型。</span>

CBAM 只新增注意力模块，原 YOLOv3 检测头的参数名和三尺度输出保持兼容，预训练权重可以迁移到共同层。

### 4. RT-DETR-L

    & $python '训练_RTDETR.py' --model 'rtdetr-l.pt' --epochs 50 --batch 2 --imgsz 640 --name 'RT-DETR先进模型' --device 0

如果 rtdetr-l.pt 尚未缓存，Ultralytics 会按本机配置获取预训练权重。训练前先确认网络和缓存可用。

## 消融训练

消融只在验证集上比较，不能替代四个主模型的测试集结果。

<span style="color: purple"><del>& $python '训练_YOLOv3.py' --variant cbam-small --augmentation mosaic --weights 'yolov3.pt' --epochs 50 --batch 4 --name 'YOLOv3_CBAM单尺度' --device 0</del> 单尺度 CBAM 消融可运行 `训练_YOLOv3_CBAM.py` 并选择 `cbam-small` 运行配置。</span>
<span style="color: purple"><del>& $python '训练_YOLOv3.py' --variant baseline --augmentation basic --weights 'yolov3.pt' --epochs 50 --batch 4 --name 'YOLOv3_基础预处理' --device 0</del> 基础预处理消融使用 `训练_YOLOv3.py`，将增强方式设为 `basic`。</span>
<span style="color: purple"><del>& $python '训练_YOLOv3.py' --variant baseline --augmentation geometry --weights 'yolov3.pt' --epochs 50 --batch 4 --name 'YOLOv3_几何增强' --device 0</del> 几何增强消融使用 `训练_YOLOv3.py`，将增强方式设为 `geometry`。</span>

YOLOv3基准模型作为 Mosaic 增强组，与基础预处理组和几何增强组构成数据增强控制变量。

## 统一测试集评估、ONNX 和错误分析

<span style="color: purple"><del>四个主模型训练完成后，运行下面的命令。此命令才会导出 ONNX，并在测试集上分别使用 PyTorch 和 ONNX Runtime 推理。当前脚本采用 CPU、FP32、固定 640×640 输入、固定线程数、5 次预热和 IoU 0.50 的统计口径。

    & $python '统一测试集评估.py' --comparison test --threads 4 --warmup 5 --confidence 0.25</del> 四个主模型训练完成后，在 PyCharm 中打开 `统一测试集评估.py` 并点击运行。默认评估测试集上的四个主模型，PyTorch 和 ONNX Runtime 均使用 `cuda:0`（RTX 4060 Laptop GPU、FP32）。脚本会导出 ONNX，并采用固定 640×640 输入、5 次预热和 IoU 0.50 的统计口径。PyCharm 项目解释器需选择 `E:\anacada\envs\demo\python.exe`，该环境已验证支持 CUDA 和 ONNX Runtime CUDA provider。</span>

消融使用验证集，不会把消融模型混入四模型主表。

    & $python '统一测试集评估.py' --comparison network --threads 4 --warmup 5 --confidence 0.25
    & $python '统一测试集评估.py' --comparison augmentation --threads 4 --warmup 5 --confidence 0.25

每次评估会生成新的输出目录，包含 metrics.csv、每个模型的预测 JSON、每类 AP、误检和漏检样例、置信度曲线以及测试集用的 model.onnx。

## 数据重新划分

当前划分已经核验，不需要重新运行。若要重新生成，必须指定一个不存在的新目录。

<span style="color: purple"><del>& $python '准备数据集划分.py' --output '划分后数据集_重新生成'</del> 本项目已使用核验过的 `划分后数据集`，根目录不再包含数据重新划分脚本。</span>

<span style="color: purple"><del>生成器按采集组分配数据，检查缺失标签、非法坐标和重复图像，并输出 dataset.yaml、train.txt、val.txt、test.txt 和 split_summary.json。</del> 现有划分已核验，训练直接使用 `划分后数据集/dataset.yaml`。</span>

## 当前交付边界

本次只完成代码检查、数据核验、入口补齐、ONNX 前向冒烟检查和目录清理，没有启动任何训练，也没有生成训练权重或训练指标。


