"""Fine-tune RT-DETR on the grouped YOLO-format dataset split."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import RTDETR


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "weights" / "pretrained" / "rtdetr-l.pt"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name", default="RT-DETR先进模型")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    project = ROOT / "outputs" / "experiments"
    if (project / args.name).exists():
        parser.error(f"Run directory already exists: {project / args.name}. Use --name.")
    model = RTDETR(args.model)
    model.train(
        data=str(ROOT / "data" / "processed" / "dataset.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        project=str(project),
        name=args.name,
        exist_ok=False,
        seed=20261212,
        patience=12,
        amp=True,
        plots=True,
        val=True,
    )


if __name__ == "__main__":
    main()
