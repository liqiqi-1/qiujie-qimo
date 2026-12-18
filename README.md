# 能耗标识与外观缺陷目标检测

本项目使用同一份能耗标识图像数据训练 Faster R-CNN、YOLOv3、YOLOv3-CBAM 和 RT-DETR，并在固定测试集上比较检测性能、误检漏检及 PyTorch 与 ONNX Runtime 的推理速度。图像由项目采集整理，目标框使用 LabelImg 标注并导出为 YOLO 格式。YOLOv3 消融实验分别考察几何数据增强、Mosaic 数据增强和残差 CBAM 的配置效果。

## 目录结构

```text
项目根目录/
├── 运行_网络消融.py              # PyCharm 入口
├── 运行_数据增强消融.py          # PyCharm 入口
├── 运行_最终测试.py              # PyCharm 入口
├── src/
│   ├── training/                 # 四种模型训练及共享 CBAM 实现
│   └── evaluation/               # 统一验证集与测试集评估
├── data/processed/               # 已核验的数据集、划分和数据配置
├── weights/pretrained/           # 预训练权重
├── third_party/yolov3/            # YOLOv3 上游源码副本
├── configs/training/              # 各实验超参数配置
├── outputs/experiments/            # 训练检查点、日志、评估和 ONNX 结果
└── docs/
    ├── paper/                     # 实验论文及插图
    ├── reference/                 # 实验报告册原件
    └── archive/                   # 历史说明文件
```

## 运行环境

本机已验证环境为 Windows 11、Python 3.9.25、PyTorch 2.7.0+cu128、torchvision 0.22.0+cu128、Ultralytics 8.4.236 和 ONNX Runtime GPU 1.19.2。GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU，显存 8 GB。项目原 PyCharm 配置选择 Python 3.9。若在另一台机器上使用，请先为本机 CUDA 版本安装匹配的 PyTorch 和 torchvision，再执行 `python -m pip install -r requirements.txt`。第三方 YOLOv3 源码随项目保存，许可证和上游记录见 `third_party/yolov3`。

数据配置 `data/processed/dataset.yaml` 中的 `path` 是本项目当前磁盘上的绝对路径。将整个项目移动到其他位置后，需将它更新为新位置下的 `data/processed`。

## PyCharm 运行顺序

1. 打开项目根目录并确认项目解释器是包含 PyTorch CUDA、torchvision、pycocotools 和 ONNX Runtime GPU 的 Python 3.9 环境。
2. 右键运行 `运行_网络消融.py`。它训练三尺度与单尺度残差 CBAM，随后对验证集进行网络结构消融评估。
3. 右键运行 `运行_数据增强消融.py`。它训练基础预处理和几何增强组，随后对验证集进行数据增强评估。YOLOv3 基准模型作为几何增强加 Mosaic 组。
4. 右键运行 `运行_最终测试.py`。它对 Faster R-CNN、YOLOv3、全尺度 CBAM 和 RT-DETR 在测试集进行统一评估，并导出 ONNX、执行 PyTorch 和 ONNX Runtime 推理。

每个入口均固定实验设置、直接执行，不读取命令行参数。已存在完整检查点和评估目录时会跳过对应步骤。中断训练可使用该实验目录下非空的 `weights/last.pt` 续训。入口会拒绝覆盖既有评估目录。

评估依赖 CUDA 可用的 ONNX Runtime。启动后应在日志中看到 `CUDAExecutionProvider`。Faster R-CNN 的 ONNX 图还包含部分 CPU 节点，最终墙钟计时会反映实际 provider 分配和设备同步。

## 结果位置

- `outputs/experiments/评估_network_GPU_最终/metrics.csv`：网络结构消融验证集结果。
- `outputs/experiments/评估_augmentation_GPU_最终/metrics.csv`：数据增强消融验证集结果。
- `outputs/experiments/评估_test_GPU_最终/metrics.csv`：四个主模型的 PyTorch 与 ONNX 测试集结果。
- 同一评估目录包含评估协议、逐图预测、分类别 AP、误检漏检记录、可视化样例、曲线和导出的 ONNX 文件。

实验论文终版 Word 文件为 `docs/paper/目标检测综合实验论文_终版.docx`，实验报告册填写稿为 `docs/report/实验报告_目标检测综合实验.docx`。论文正文、图表、报告中使用的 1.5.2 网络消融代码截图见 `docs/paper` 和 `docs/report_assets`。实验报告册逐项核验表见 `docs/实验报告要求核验.md`。课程 10–12 页 PPT 尚未制作。

## 实验结果口径

四个主模型使用同一测试图像划分、640 输入和固定评估代码。COCO mAP 使用置信度下限 0.001，推理耗时使用 5 张图预热，报告工作点 Precision、Recall、FP 与 FN 使用置信度 0.25 和 IoU 0.50。消融比较使用同一验证集和同一统一评估代码。论文不会混用 CBAM 单模型训练验收报告与统一消融表的 mAP 数值，因二者使用不同评估实现和工作点。

Faster R-CNN 35 轮训练日志与项目训练脚本的默认 epochs 相符，论文按该入口默认记录 batch size 1、640 输入、GPU 0、AdamW 和 StepLR 参数。LabelImg 导出的 YOLO 标注、固定随机种子与分层结果见 `data/processed`。
