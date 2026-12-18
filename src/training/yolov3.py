"""Train the official YOLOv3 baseline and its augmentation ablations."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
YOLOV3_ROOT = ROOT / "third_party" / "yolov3"
sys.path.insert(0, str(YOLOV3_ROOT))
os.environ.setdefault("YOLOv3_AUTOINSTALL", "false")

import train as yolo_train  # noqa: E402
from utils import dataloaders  # noqa: E402

RESULTS = ROOT / "outputs" / "experiments"
CONFIGS = ROOT / "configs" / "training"
DATASET_CONFIG = ROOT / "data" / "processed" / "dataset.yaml"
RUN_NAMES = {
    "basic": "YOLOv3_基础预处理",
    "geometry": "YOLOv3_几何增强",
    "mosaic": "YOLOv3基准模型",
}


class NoAlbumentations:
    """Keep the optional image-only transforms out of the augmentation comparison."""

    def __init__(self, size):
        pass

    def __call__(self, image, labels):
        return image, labels


def augmentation_hyp(path: Path, mode: str) -> dict:
    hyp = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
                "perspective", "flipud", "fliplr", "mosaic", "mixup", "copy_paste"):
        hyp[key] = 0.0
    if mode != "basic":
        # Preserve orientation of text printed on the labels.
        hyp.update(degrees=5.0, translate=0.05, scale=0.2)
    if mode == "mosaic":
        hyp["mosaic"] = 1.0
    return hyp


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "pretrained" / "yolov3.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name")
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume an interrupted run from its last.pt using the original experiment settings.",
    )
    parser.add_argument("--hyp", type=Path, default=YOLOV3_ROOT / "data" / "hyps" / "hyp.scratch-low.yaml")


def run_training(parser, args, default_name, augmentation, model_class=None) -> None:
    """Use identical training settings for the YOLOv3 control and treatment groups."""
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 64 or args.imgsz % 32:
        parser.error("Use positive --epochs and --batch, and --imgsz >= 64 divisible by 32.")
    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select the project's GPU interpreter or use --device cpu.")
    if not DATASET_CONFIG.is_file() or not args.hyp.is_file():
        parser.error(f"Missing dataset configuration or hyperparameters: {DATASET_CONFIG}, {args.hyp}")
    expected_hyp = augmentation_hyp(args.hyp, augmentation)
    model_class = model_class or yolo_train.Model

    if args.resume:
        resume = args.resume.resolve()
        if not resume.is_file() or not resume.stat().st_size:
            parser.error(f"Checkpoint missing or empty: {resume}")
        if resume.name != "last.pt" or resume.parent.name != "weights":
            parser.error("--resume must point to the interrupted run's weights/last.pt.")
        run_dir = resume.parent.parent
        checkpoint = yolo_train.torch_load(resume, map_location="cpu")
        if checkpoint.get("optimizer") is None or checkpoint["epoch"] + 1 >= checkpoint["opt"]["epochs"]:
            parser.error("Resume requires an interrupted run's checkpoint with optimizer state.")
        if type(checkpoint["model"]) is not model_class:
            parser.error("The checkpoint and the requested variant refer to different architectures.")
        hyp_path = run_dir / "hyp.yaml"
        if not hyp_path.is_file() or yaml.safe_load(hyp_path.read_text(encoding="utf-8")) != expected_hyp:
            parser.error("Use the same --augmentation and --hyp as the interrupted run.")
        del checkpoint
    else:
        name = args.name or default_name
        if Path(name).name != name or name in (".", ".."):
            parser.error("--name must be a folder name.")
        run_dir = RESULTS / name
        if run_dir.exists():
            parser.error(f"Run directory already exists: {run_dir}. Use --name or --resume.")
        if not args.weights.is_file() or not args.weights.stat().st_size:
            parser.error(f"Pretrained weights missing or empty: {args.weights}")
        hyp_path = CONFIGS / name / "hyp.yaml"
        hyp_path.parent.mkdir(parents=True, exist_ok=True)
        hyp_path.write_text(yaml.safe_dump(expected_hyp), encoding="utf-8")

    original_augmentation = dataloaders.Albumentations
    original_model = yolo_train.Model
    original_validation = yolo_train.validate.run

    def validate_fp32(*validation_args, **kwargs):
        # Casting the live EMA model replaces tensors cached by the EMA updater.
        kwargs["half"] = False
        return original_validation(*validation_args, **kwargs)

    dataloaders.Albumentations = NoAlbumentations
    yolo_train.Model = model_class
    yolo_train.validate.run = validate_fp32
    try:
        yolo_train.run(
            data=str(DATASET_CONFIG),
            cfg=str(YOLOV3_ROOT / "models" / "yolov3.yaml"),
            weights=str(args.weights.resolve()),
            hyp=str(hyp_path.resolve()),
            epochs=args.epochs,
            batch_size=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=0,
            project=str(run_dir.parent),
            name=run_dir.name,
            exist_ok=False,
            resume=str(args.resume.resolve()) if args.resume else False,
            seed=20261212,
            patience=0,
            save_period=-1,
        )
        for filename in ("best.pt", "last.pt"):
            path = run_dir / "weights" / filename
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Training did not produce a usable checkpoint: {path}")
            checkpoint = yolo_train.torch_load(path, map_location="cpu")
            if type(checkpoint.get("model")) is not model_class:
                raise RuntimeError(f"Unexpected model in checkpoint: {path}")
            del checkpoint
        print(f"Verified checkpoints: {run_dir / 'weights'}", flush=True)
    finally:
        yolo_train.validate.run = original_validation
        yolo_train.Model = original_model
        dataloaders.Albumentations = original_augmentation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--augmentation", choices=RUN_NAMES, default="mosaic")
    add_training_arguments(parser)
    args = parser.parse_args()
    run_training(parser, args, RUN_NAMES[args.augmentation], args.augmentation)


if __name__ == "__main__":
    main()
