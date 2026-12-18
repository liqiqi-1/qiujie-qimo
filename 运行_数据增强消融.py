"""IDE entry point for the YOLOv3 data-augmentation ablation."""

from __future__ import annotations

from argparse import Namespace

from src.training.yolov3 import ROOT, RESULTS, run_training
from src.evaluation.unified_test import run_comparison


EPOCHS = 50
BATCH_SIZE = 2
IMAGE_SIZE = 640
DEVICE = "0"
EVALUATION_DEVICE = "cuda:0"
HYP = ROOT / "third_party" / "yolov3" / "data" / "hyps" / "hyp.scratch-low.yaml"
WEIGHTS = ROOT / "weights" / "pretrained" / "yolov3.pt"
OUTPUT = RESULTS / "评估_augmentation_GPU_最终"


class _IDEErrorReporter:
    def error(self, message: str) -> None:
        raise RuntimeError(message)


def _checkpoint(run_name: str):
    return RESULTS / run_name / "weights" / "best.pt"


def _finished(run_name: str) -> bool:
    return all(
        path.is_file() and path.stat().st_size
        for path in (
            _checkpoint(run_name),
            RESULTS / run_name / "weights" / "last.pt",
        )
    )


def _resume_checkpoint(run_name: str):
    path = RESULTS / run_name / "weights" / "last.pt"
    return path if path.is_file() and path.stat().st_size else None


def _evaluation_finished() -> bool:
    return all((OUTPUT / filename).is_file() and (OUTPUT / filename).stat().st_size
               for filename in ("protocol.json", "metrics.csv", "curves.png"))


def _train_variant(augmentation: str, run_name: str) -> None:
    if _finished(run_name):
        print(f"已存在完整结果，跳过训练：{RESULTS / run_name}", flush=True)
        return
    args = Namespace(
        weights=WEIGHTS,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMAGE_SIZE,
        name=None,
        device=DEVICE,
        resume=_resume_checkpoint(run_name),
        hyp=HYP,
    )
    run_training(_IDEErrorReporter(), args, run_name, augmentation)


def main() -> None:
    print("开始数据增强消融：基础预处理", flush=True)
    _train_variant("basic", "YOLOv3_基础预处理")
    print("开始数据增强消融：几何增强", flush=True)
    _train_variant("geometry", "YOLOv3_几何增强")
    if _evaluation_finished():
        print(f"已存在完整评估结果，跳过评估：{OUTPUT}", flush=True)
    else:
        print("开始数据增强验证集对比", flush=True)
        run_comparison(
            "augmentation",
            threads=4,
            warmup=5,
            confidence=0.25,
            device_name=EVALUATION_DEVICE,
            output=OUTPUT,
        )


if __name__ == "__main__":
    main()
