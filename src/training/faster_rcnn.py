"""Fine-tune torchvision Faster R-CNN on the grouped YOLO dataset."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_SIZE = 640
MIN_SCORE = 0.001
MAX_DETECTIONS = 100


class YOLODetectionDataset(Dataset):
    """Read split-specific YOLO boxes, reserving category 0 for background."""

    def __init__(self, split: str) -> None:
        cfg = yaml.safe_load((DATA / "dataset.yaml").read_text(encoding="utf-8-sig"))
        self.images = sorted(path for path in (DATA / cfg[split]).iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
        if not self.images:
            raise ValueError(f"No images for split {split}")
        self.labels = DATA / "labels" / split
        names = cfg["names"]
        self.class_names = [names[index] for index in range(len(names))]

    def target(self, index: int, width: int, height: int) -> dict:
        path = self.labels / f"{self.images[index].stem}.txt"
        boxes, labels = [], []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            category, cx, cy, bw, bh = map(float, line.split())
            boxes.append([(cx - bw / 2) * width, (cy - bh / 2) * height,
                          (cx + bw / 2) * width, (cy + bh / 2) * height])
            labels.append(int(category) + 1)
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 0::2].clamp_(0, width)
        boxes[:, 1::2].clamp_(0, height)
        return {"boxes": boxes, "labels": torch.tensor(labels, dtype=torch.int64)}

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        with Image.open(self.images[index]) as image:
            target = self.target(index, *image.size)
            array = np.array(image.convert("RGB"))
        target["image_id"] = torch.tensor(index)
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255), target


def collate_batch(batch):
    return tuple(zip(*batch))


def build_model(num_classes, pretrained=False):
    model = fasterrcnn_resnet50_fpn_v2(
        weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None,
        weights_backbone=None,
        min_size=IMAGE_SIZE,
        max_size=IMAGE_SIZE,
        box_score_thresh=MIN_SCORE,
        box_detections_per_img=MAX_DETECTIONS,
    )
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, num_classes + 1)
    return model


def make_ground_truth(dataset):
    images, annotations = [], []
    for index, path in enumerate(dataset.images):
        with Image.open(path) as image:
            width, height = image.size
        images.append({"id": index, "file_name": path.name, "width": width, "height": height})
        target = dataset.target(index, width, height)
        for (x1, y1, x2, y2), label in zip(target["boxes"].tolist(), target["labels"].tolist()):
            annotations.append({"id": len(annotations) + 1, "image_id": index, "category_id": label,
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
                                "iscrowd": 0})
    ground_truth = COCO()
    ground_truth.dataset = {
        "images": images, "annotations": annotations,
        "categories": [{"id": index, "name": name} for index, name in enumerate(dataset.class_names, 1)],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth.createIndex()
    return ground_truth


def coco_predictions(image_id, boxes, labels, scores):
    return [
        {"image_id": image_id, "category_id": int(label),
         "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(score)}
        for (x1, y1, x2, y2), label, score in zip(boxes, labels, scores)
        if x2 > x1 and y2 > y1
    ]


def evaluate_coco(ground_truth, predictions):
    with contextlib.redirect_stdout(io.StringIO()):
        if predictions:
            detections = ground_truth.loadRes(predictions)
        else:
            detections = COCO()
            detections.dataset = {**ground_truth.dataset, "annotations": []}
            detections.createIndex()
        evaluator = COCOeval(ground_truth, detections, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return evaluator


@torch.inference_mode()
def validate(model, loader, ground_truth, device):
    model.eval()
    predictions = []
    for images, targets in loader:
        outputs = model([image.to(device) for image in images])
        for target, output in zip(targets, outputs):
            predictions.extend(coco_predictions(int(target["image_id"]), output["boxes"].cpu().numpy(),
                                               output["labels"].cpu().numpy(), output["scores"].cpu().numpy()))
    evaluator = evaluate_coco(ground_truth, predictions)
    return {"map50": float(evaluator.stats[1]), "map50_95": float(evaluator.stats[0])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--name", default="Faster R-CNN")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(20261212)
    random.seed(20261212)
    device = torch.device(args.device)
    output = ROOT / "outputs" / "experiments" / args.name
    if output.exists():
        parser.error(f"Run directory already exists: {output}. Use --name.")
    train_dataset = YOLODetectionDataset("train")
    classes = train_dataset.class_names
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate_batch
    )
    validation_dataset = YOLODetectionDataset("val")
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate_batch
    )

    model = build_model(len(classes), pretrained=True).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(args.epochs // 3, 1), gamma=0.3)
    output.mkdir(parents=True, exist_ok=False)
    log_path = output / "metrics.jsonl"
    best_map = -1.0
    validation_ground_truth = make_ground_truth(validation_dataset)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, targets in train_loader:
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            losses = model(images, targets)
            loss = sum(losses.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            total_loss += float(loss.detach())

        scheduler.step()
        record = {"epoch": epoch + 1, "train_loss": total_loss / max(len(train_loader), 1)}
        record.update(validate(model, validation_loader, validation_ground_truth, device))
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        checkpoint = {"model": model.state_dict(), "classes": classes, "epoch": epoch + 1}
        torch.save(checkpoint, output / "last.pt")
        if record["map50_95"] > best_map:
            best_map = record["map50_95"]
            torch.save(checkpoint, output / "best.pt")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
