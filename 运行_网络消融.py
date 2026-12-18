"""IDE entry point for the YOLOv3 CBAM network ablation."""

from __future__ import annotations

from argparse import Namespace

from src.training.yolov3 import ROOT, RESULTS
from src.training.yolov3_cbam import run_cbam_experiment
from src.evaluation.unified_test import run_comparison


EPOCHS = 50
BATCH_SIZE = 2
IMAGE_SIZE = 640
DEVICE = "0"
EVALUATION_DEVICE = "cuda:0"
OUTPUT = RESULTS / "评估_network_GPU_最终"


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
            RESULTS / run_name / "validation_acceptance.json",
        )
    )


def _resume_checkpoint(run_name: str):
    path = RESULTS / run_name / "weights" / "last.pt"
    return path if path.is_file() and path.stat().st_size else None


def _evaluation_finished() -> bool:
    return all((OUTPUT / filename).is_file() and (OUTPUT / filename).stat().st_size
               for filename in ("protocol.json", "metrics.csv", "curves.png"))


def _train_variant(variant: str, run_name: str) -> None:
    if _finished(run_name):
        print(f"已存在完整结果，跳过训练：{RESULTS / run_name}", flush=True)
        return
    args = Namespace(
        variant=variant,
        weights=ROOT / "weights" / "pretrained" / "yolov3.pt",
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMAGE_SIZE,
        name=None,
        device=DEVICE,
        resume=_resume_checkpoint(run_name),
        hyp=ROOT / "third_party" / "yolov3" / "data" / "hyps" / "hyp.scratch-low.yaml",
    )
    run_cbam_experiment(args, _IDEErrorReporter())


def main() -> None:
    print("开始网络结构消融：三尺度残差 CBAM", flush=True)
    _train_variant("cbam", "YOLOv3_CBAM全尺度")
    print("开始网络结构消融：单尺度残差 CBAM", flush=True)
    _train_variant("cbam-small", "YOLOv3_CBAM单尺度")
    if _evaluation_finished():
        print(f"已存在完整评估结果，跳过评估：{OUTPUT}", flush=True)
    else:
        print("开始网络结构验证集对比", flush=True)
        run_comparison(
            "network",
            threads=4,
            warmup=5,
            confidence=0.25,
            device_name=EVALUATION_DEVICE,
            output=OUTPUT,
        )


if __name__ == "__main__":
    main()
