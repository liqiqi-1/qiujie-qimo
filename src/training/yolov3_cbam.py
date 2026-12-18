"""Train residual-CBAM YOLOv3 and compare it with the YOLOv3 baseline on validation data."""

# 241411040146
#李琪琪

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from src.training.yolov3 import (  # noqa: E402
    DATASET_CONFIG,
    ROOT,
    YOLOV3_ROOT,
    add_training_arguments,
    run_training,
)
import train as yolo_train  # noqa: E402
import models.yolo as yolo_models  # noqa: E402
from models.yolo import Detect, Model as YOLOv3Model  # noqa: E402


class CBAM(nn.Module):
    """Legacy multiplicative CBAM used to load earlier checkpoints."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        average = torch.mean(features, dim=(2, 3), keepdim=True)
        maximum = torch.amax(features, dim=(2, 3), keepdim=True)
        channel_attention = torch.sigmoid(self.channel_mlp(average) + self.channel_mlp(maximum))
        attended = features * channel_attention
        spatial_average = torch.mean(attended, dim=1, keepdim=True)
        spatial_maximum = torch.amax(attended, dim=1, keepdim=True)
        spatial_attention = torch.sigmoid(self.spatial(torch.cat((spatial_average, spatial_maximum), dim=1)))
        return attended * spatial_attention


class ResidualCBAM(nn.Module):
    """Add a learnable, initially identity-preserving CBAM residual to a feature map."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        average = torch.mean(features, dim=(2, 3), keepdim=True)
        maximum = torch.amax(features, dim=(2, 3), keepdim=True)
        channel_attention = torch.sigmoid(self.channel_mlp(average) + self.channel_mlp(maximum))
        attended = features * channel_attention
        spatial_average = torch.mean(attended, dim=1, keepdim=True)
        spatial_maximum = torch.amax(attended, dim=1, keepdim=True)
        spatial_attention = torch.sigmoid(self.spatial(torch.cat((spatial_average, spatial_maximum), dim=1)))
        return features + self.residual_scale * attended * spatial_attention


class CBAMDetect(Detect):
    """Legacy detector that applies multiplicative CBAM before its detection branches."""

    def forward(self, features):
        for index, attention in self.attention.items():
            features[int(index)] = attention(features[int(index)])
        return super().forward(features)


class ResidualCBAMDetect(Detect):
    """Apply residual CBAM before the selected detection branches."""

    def forward(self, features):
        for index, attention in self.attention.items():
            features[int(index)] = attention(features[int(index)])
        return super().forward(features)


class CBAMYOLOv3(YOLOv3Model):
    """Legacy YOLOv3 architecture retained for loading previous CBAM checkpoints."""

    all_scales = True
    attention_type = CBAM
    detect_type = CBAMDetect

    def __init__(self, cfg="yolov3.yaml", ch=3, nc=None, anchors=None) -> None:
        super().__init__(cfg=cfg, ch=ch, nc=nc, anchors=anchors)
        head = self.model[-1]
        if head.nl != 3:
            raise ValueError("The CBAM model requires the three-scale YOLOv3 detector.")
        indices = range(head.nl) if self.all_scales else [int(head.stride.argmin())]
        head.__class__ = self.detect_type
        head.attention = nn.ModuleDict(
            {str(index): self.attention_type(head.m[index].in_channels) for index in indices}
        )
        head.type = self.detect_type.__name__
        head.np = sum(parameter.numel() for parameter in head.parameters())


class SmallScaleCBAMYOLOv3(CBAMYOLOv3):
    """Legacy single-scale CBAM architecture retained for checkpoint compatibility."""

    all_scales = False


class ResidualCBAMYOLOv3(CBAMYOLOv3):
    """YOLOv3 with identity-initialized residual CBAM on all three detection scales."""

    attention_type = ResidualCBAM
    detect_type = ResidualCBAMDetect


class SmallScaleResidualCBAMYOLOv3(ResidualCBAMYOLOv3):
    """Residual-CBAM ablation on the highest-resolution detection scale."""

    all_scales = False


for _checkpoint_class in (
    CBAM,
    ResidualCBAM,
    CBAMDetect,
    ResidualCBAMDetect,
    CBAMYOLOv3,
    SmallScaleCBAMYOLOv3,
    ResidualCBAMYOLOv3,
    SmallScaleResidualCBAMYOLOv3,
):
    _checkpoint_class.__module__ = "models.yolo"
    setattr(yolo_models, _checkpoint_class.__name__, _checkpoint_class)

MODELS = {
    "cbam": ResidualCBAMYOLOv3,
    "cbam-small": SmallScaleResidualCBAMYOLOv3,
    "cbam-legacy": CBAMYOLOv3,
}
RESULTS = ROOT / "outputs" / "experiments"
BASELINE_CHECKPOINT = RESULTS / "YOLOv3基准模型" / "weights" / "best.pt"
ACCEPTANCE_FILE = "validation_acceptance.json"
ACTIVE_CHECKPOINT_FILE = RESULTS / "active_cbam_checkpoint.json"


def validate_checkpoint(checkpoint: Path, output: Path, args) -> dict:
    """Evaluate a checkpoint on the fixed validation split with the official YOLOv3 validator."""
    results, _, _ = yolo_train.validate.run(
        data=str(DATASET_CONFIG),
        weights=str(checkpoint),
        batch_size=max(args.batch, 1),
        imgsz=args.imgsz,
        conf_thres=0.001,
        iou_thres=0.6,
        task="val",
        device=args.device,
        workers=0,
        project=str(output),
        name=checkpoint.parent.parent.name,
        exist_ok=False,
        half=False,
        plots=False,
    )
    return {
        "precision": float(results[0]),
        "recall": float(results[1]),
        "map50": float(results[2]),
        "map50_95": float(results[3]),
    }


def _report_error(parser, message: str) -> None:
    if parser is None:
        raise RuntimeError(message)
    parser.error(message)


def run_cbam_experiment(args, parser=None) -> dict:
    """Train one CBAM variant and record its validation acceptance report."""
    if not BASELINE_CHECKPOINT.is_file() or not BASELINE_CHECKPOINT.stat().st_size:
        _report_error(parser, f"YOLOv3 baseline checkpoint is missing or empty: {BASELINE_CHECKPOINT}")
    if args.variant not in MODELS:
        _report_error(parser, f"Unknown CBAM variant: {args.variant}")
    default_name = "YOLOv3_CBAM全尺度" if args.variant == "cbam" else "YOLOv3_CBAM单尺度"
    run_training(parser, args, default_name, "mosaic", MODELS[args.variant])
    run_dir = args.resume.resolve().parent.parent if args.resume else RESULTS / (args.name or default_name)
    candidate_checkpoint = run_dir / "weights" / "best.pt"
    if not candidate_checkpoint.is_file() or not candidate_checkpoint.stat().st_size:
        raise FileNotFoundError(f"Training ended without a best checkpoint: {candidate_checkpoint}")

    validation_dir = run_dir / "validation"
    validation_dir.mkdir(exist_ok=False)
    print("Validating YOLOv3 baseline on the validation split.", flush=True)
    baseline = validate_checkpoint(BASELINE_CHECKPOINT, validation_dir, args)
    print("Validating residual-CBAM candidate on the same validation split.", flush=True)
    candidate = validate_checkpoint(candidate_checkpoint, validation_dir, args)

    map50_95_gain = candidate["map50_95"] - baseline["map50_95"]
    map50_gain = candidate["map50"] - baseline["map50"]
    passed = map50_95_gain > 0 and map50_gain >= 0
    report = {
        "variant": args.variant,
        "split": "val",
        "baseline_checkpoint": str(BASELINE_CHECKPOINT),
        "candidate_checkpoint": str(candidate_checkpoint),
        "baseline": baseline,
        "candidate": candidate,
        "gain": {"map50": map50_gain, "map50_95": map50_95_gain},
        "acceptance_rule": "candidate map50-95 > baseline and candidate map50 >= baseline",
        "passed": passed,
        "status": "通过验证集优化验收" if passed else "候选模型保留，结果低于基线",
    }
    (run_dir / ACCEPTANCE_FILE).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.variant == "cbam":
        ACTIVE_CHECKPOINT_FILE.write_text(
            json.dumps({"checkpoint": str(candidate_checkpoint.resolve()), "validation": report},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train residual-CBAM YOLOv3 and validate against the baseline.")
    parser.add_argument("--variant", choices=MODELS, default="cbam")
    add_training_arguments(parser)
    args = parser.parse_args()
    run_cbam_experiment(args, parser)


if __name__ == "__main__":
    main()
