"""Evaluate and deploy the four detectors; run auxiliary comparisons on validation."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.ops import batched_nms, box_iou

from src.training.faster_rcnn import (
    IMAGE_SIZE, MAX_DETECTIONS, MIN_SCORE, ROOT, YOLODetectionDataset, build_model,
    coco_predictions, evaluate_coco, make_ground_truth,
)

RESULTS = ROOT / "outputs" / "experiments"
RUNS = {
    "faster": ("Faster R-CNN", "best.pt", "faster"),
    "yolov3": ("YOLOv3基准模型", "weights/best.pt", "yolo"),
    "cbam": ("YOLOv3_CBAM全尺度", "weights/best.pt", "yolo"),
    "rtdetr": ("RT-DETR先进模型", "weights/best.pt", "rtdetr"),
    "cbam-small": ("YOLOv3_CBAM单尺度", "weights/best.pt", "yolo"),
    "basic": ("YOLOv3_基础预处理", "weights/best.pt", "yolo"),
    "geometry": ("YOLOv3_几何增强", "weights/best.pt", "yolo"),
}
COMPARISONS = {
    "test": ("faster", "yolov3", "cbam", "rtdetr"),
    "network": ("yolov3", "cbam-small", "cbam"),
    "augmentation": ("basic", "geometry", "yolov3"),
}
_THREADS_CONFIGURED = False


def default_checkpoint(name):
    if name == "cbam":
        active_file = RESULTS / "active_cbam_checkpoint.json"
        if active_file.is_file():
            active = json.loads(active_file.read_text(encoding="utf-8"))
            checkpoint = Path(active["checkpoint"])
            if checkpoint.is_file() and checkpoint.stat().st_size:
                return checkpoint
    return RESULTS / RUNS[name][0] / RUNS[name][1]


class InferenceModel(torch.nn.Module):
    def __init__(self, model, kind):
        super().__init__()
        self.model = model
        self.kind = kind

    def forward(self, images):
        output = self.model([images[0]] if self.kind == "faster" else images)
        if self.kind == "faster":
            detection = output[0]
            return detection["boxes"], detection["scores"], detection["labels"]
        return output[0] if isinstance(output, (tuple, list)) else output


def load_model(kind, checkpoint, class_names, device):
    if kind == "faster":
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        names = state["classes"]
        model = build_model(len(class_names))
        model.load_state_dict(state["model"])
    elif kind == "yolo":
        import src.training.yolov3_cbam  # Registers custom classes needed by YOLO checkpoints.
        from models.experimental import attempt_load

        model = attempt_load(str(checkpoint), device=device, fuse=False)
        names = model.names
    else:
        from ultralytics import RTDETR

        model = RTDETR(str(checkpoint)).model
        names = model.names
    names = [names[index] for index in range(len(names))]
    if names != class_names:
        raise ValueError(f"Checkpoint classes do not match dataset.yaml: {checkpoint}")
    return InferenceModel(model.float().to(device).eval(), kind).eval()


def preprocess(path, kind):
    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    left = top = 0
    if kind == "yolo":
        scale = IMAGE_SIZE / max(width, height)
        resized = (max(1, round(width * scale)), max(1, round(height * scale)))
        left, top = ((IMAGE_SIZE - length) // 2 for length in resized)
        canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (114, 114, 114))
        canvas.paste(image.resize(resized, Image.Resampling.BILINEAR), (left, top))
    else:
        resized = (IMAGE_SIZE, IMAGE_SIZE)
        canvas = image.resize(resized, Image.Resampling.BILINEAR)
    rgb = np.ascontiguousarray(np.asarray(canvas).transpose(2, 0, 1)[None], dtype=np.float32)
    rgb /= 255.0
    return rgb, (width, height, resized[0], resized[1], left, top)


def xywh_to_corners(boxes):
    half = boxes[:, 2:] / 2
    return torch.cat((boxes[:, :2] - half, boxes[:, :2] + half), dim=1)


def postprocess(outputs, kind, geometry):
    if kind == "faster":
        boxes, scores, labels = outputs
    else:
        raw = outputs[0][0]
        if kind == "yolo":
            scores, labels = (raw[:, 4:5] * raw[:, 5:]).max(dim=1)
            keep = torch.where(scores >= MIN_SCORE)[0]
            keep = keep[scores[keep].argsort(descending=True)[:30000]]
            boxes = xywh_to_corners(raw[keep, :4])
            scores, labels = scores[keep], labels[keep]
            keep = batched_nms(boxes, scores, labels, 0.60)[:MAX_DETECTIONS]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep] + 1
        else:
            boxes = xywh_to_corners(raw[:, :4] * IMAGE_SIZE)
            scores, labels = raw[:, 4], raw[:, 5].long() + 1

    keep = torch.where(scores >= MIN_SCORE)[0]
    keep = keep[scores[keep].argsort(descending=True, stable=True)[:MAX_DETECTIONS]]
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    width, height, resized_w, resized_h, left, top = geometry
    boxes[:, 0::2] = ((boxes[:, 0::2] - left) * width / resized_w).clamp(0, width)
    boxes[:, 1::2] = ((boxes[:, 1::2] - top) * height / resized_h).clamp(0, height)
    return boxes.cpu().numpy(), labels.cpu().numpy(), scores.cpu().numpy()


def pytorch_forward(model, rgb, device):
    with torch.no_grad():
        outputs = model(torch.from_numpy(rgb).to(device))
    return (outputs,) if isinstance(outputs, torch.Tensor) else outputs


def export_onnx(model, path, example):
    output_names = ["boxes", "scores", "labels"] if model.kind == "faster" else ["detections"]
    device = next(model.parameters()).device
    with torch.no_grad():
        torch.onnx.export(model, torch.from_numpy(example).to(device), str(path), input_names=["images"],
                          output_names=output_names, opset_version=17, dynamo=False)


def onnx_runner(path, threads, device):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options,
        providers=[("CUDAExecutionProvider", {"device_id": str(device.index or 0)})],
    )
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("ONNX Runtime did not initialize CUDAExecutionProvider.")

    def run(rgb):
        return tuple(torch.from_numpy(output) for output in session.run(None, {"images": rgb}))

    return run


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def predict_split(run, dataset, kind, warmup, device):
    example, _ = preprocess(dataset.images[0], kind)
    for _ in range(warmup):
        run(example)
    synchronize(device)
    predictions = []
    total, inference = 0.0, 0.0
    for index, path in enumerate(dataset.images):
        started = time.perf_counter()
        rgb, geometry = preprocess(path, kind)
        before_model = time.perf_counter()
        outputs = run(rgb)
        synchronize(device)
        inference += time.perf_counter() - before_model
        detected = postprocess(outputs, kind, geometry)
        synchronize(device)
        total += time.perf_counter() - started
        predictions.extend(coco_predictions(index, *detected))
    return predictions, {"inference_ms": 1000 * inference / len(dataset), "end_to_end_ms": 1000 * total / len(dataset)}


def box_corners(items):
    boxes = torch.tensor([item["bbox"] for item in items]).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def match_detections(ground_truth, predictions):
    by_image = {}
    for item in sorted(predictions, key=lambda p: p["score"], reverse=True):
        by_image.setdefault(item["image_id"], []).append(item)
    matches = []
    for image_id in ground_truth.getImgIds():
        expected = ground_truth.imgToAnns[image_id]
        predicted = by_image.get(image_id, [])
        ious = box_iou(box_corners(predicted), box_corners(expected)).tolist()
        used = set()
        for item, overlaps in zip(predicted, ious):
            candidates = [index for index, iou in enumerate(overlaps)
                          if iou >= 0.5 and index not in used and expected[index]["category_id"] == item["category_id"]]
            match = max(candidates, key=overlaps.__getitem__, default=None)
            if match is not None:
                used.add(match)
            matches.append((item, expected[match]["id"] if match is not None else None))
    return matches


def summarize(ground_truth, predictions, confidence):
    evaluator = evaluate_coco(ground_truth, predictions)
    matches = match_detections(ground_truth, predictions)
    selected = [(item, match) for item, match in matches if item["score"] >= confidence]
    matched_ids = {match for _, match in selected if match is not None}
    false_positives = [item for item, match in selected if match is None]
    false_negatives = [item for item in ground_truth.anns.values() if item["id"] not in matched_ids]
    tp = len(matched_ids)
    summary = {
        "map50": float(evaluator.stats[1]),
        "map50_95": float(evaluator.stats[0]),
        "precision": tp / max(len(selected), 1),
        "recall": tp / max(len(ground_truth.anns), 1),
        "tp": tp, "fp": len(false_positives), "fn": len(false_negatives),
    }
    class_ap50 = {}
    for index, category_id in enumerate(evaluator.params.catIds):
        precision = evaluator.eval["precision"][0, :, index, 0, -1]
        values = precision[precision >= 0]
        class_ap50[ground_truth.cats[category_id]["name"]] = float(values.mean()) if len(values) else None
    records = sorted(matches, key=lambda result: result[0]["score"], reverse=True)
    scores = np.array([item["score"] for item, _ in records])
    cumulative_tp = np.cumsum([match is not None for _, match in records])
    # Sample thresholds uniformly for comparability and include the report operating point.
    curve = []
    for threshold in sorted({confidence, *np.linspace(MIN_SCORE, 1.0, 201)}):
        count = int(np.searchsorted(-scores, -threshold, side="right"))
        tp = int(cumulative_tp[count - 1]) if count else 0
        curve.append({"confidence": float(threshold), "precision": tp / max(count, 1),
                      "recall": tp / max(len(ground_truth.anns), 1),
                      "fp": count - tp, "fn": len(ground_truth.anns) - tp})
    return summary, {"per_class_ap50": class_ap50, "false_positives": false_positives,
                     "false_negatives": false_negatives, "curve": curve}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_examples(dataset, ground_truth, details, output):
    by_image = {}
    for role in ("false_positives", "false_negatives"):
        for item in details[role]:
            by_image.setdefault(item["image_id"], []).append((role, item))
    examples = sorted(by_image, key=lambda index: (-len(by_image[index]), index))[:5]
    for index in examples:
        with Image.open(dataset.images[index]) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        boxes = [("GT", item) for item in ground_truth.imgToAnns[index]] + by_image[index]
        for role, item in boxes:
            x, y, w, h = item["bbox"]
            label, color = {"GT": ("GT", "lime"), "false_positives": ("FP", "red"),
                            "false_negatives": ("FN", "orange")}[role]
            draw.rectangle((x, y, x + w, y + h), outline=color, width=2)
            suffix = f" {item['score']:.2f}" if "score" in item else ""
            offset = 13 if label == "FN" else 0
            draw.text((x, max(0, y - offset)), f"{label} {item['category_id'] - 1}{suffix}", fill=color,
                      stroke_width=1, stroke_fill="black")
        image.save(output / f"example_{index:04d}.png")


def save_curves(output, curves):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name, curve in curves.items():
        axes[0].plot([row["recall"] for row in curve], [row["precision"] for row in curve], label=name)
        confidence = [row["confidence"] for row in curve]
        axes[1].plot(confidence, [row["fp"] for row in curve], label=f"{name} FP")
        axes[1].plot(confidence, [row["fn"] for row in curve], "--", label=f"{name} FN")
    axes[0].set(xlabel="Recall (IoU 0.50)", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].set(xlabel="Confidence", ylabel="Count")
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
    figure.savefig(output / "curves.png", dpi=170)
    plt.close(figure)


def run_comparison(
    comparison: str,
    threads: int = 4,
    warmup: int = 5,
    confidence: float = 0.25,
    device_name: str = "cuda:0",
    output: Path | None = None,
    checkpoint_overrides: dict[str, Path] | None = None,
):
    """Run a comparison directly from Python or an IDE run button."""
    if comparison not in COMPARISONS:
        raise ValueError(f"Unknown comparison: {comparison}. Choose from {', '.join(COMPARISONS)}.")
    if threads < 1 or warmup < 0 or not MIN_SCORE <= confidence <= 1:
        raise ValueError("Use positive threads, nonnegative warmup, and confidence between 0.001 and 1.")
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU evaluation requires an available CUDA device, for example cuda:0.")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {device.index} is unavailable.")
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(f"ONNX Runtime with CUDA support is required: {error}") from error
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime CUDAExecutionProvider is unavailable in this environment.")

    names = COMPARISONS[comparison]
    checkpoints = {name: default_checkpoint(name) for name in names}
    for name, path in (checkpoint_overrides or {}).items():
        if name not in checkpoints:
            raise ValueError(f"Checkpoint override name must be one of {', '.join(names)}: {name}")
        checkpoints[name] = Path(path).resolve()
    missing = [str(path) for path in checkpoints.values()
               if not path.is_file() or not path.stat().st_size]
    if missing:
        raise FileNotFoundError("Missing checkpoints. Complete training first:\n" + "\n".join(missing))
    split = "test" if comparison == "test" else "val"
    output = Path(output) if output is not None else RESULTS / f"评估_{comparison}_GPU"
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    global _THREADS_CONFIGURED
    torch.set_num_threads(threads)
    if not _THREADS_CONFIGURED:
        torch.set_num_interop_threads(1)
        _THREADS_CONFIGURED = True
    dataset = YOLODetectionDataset(split)
    ground_truth = make_ground_truth(dataset)
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_text(json.dumps({
        "split": split, "images": len(dataset), "input_size": IMAGE_SIZE, "device": str(device),
        "onnx_execution_provider": "CUDAExecutionProvider",
        "precision": "FP32", "threads": threads, "warmup_images": warmup,
        "map_min_score": MIN_SCORE, "max_detections_per_image": MAX_DETECTIONS,
        "precision_recall_confidence": confidence, "match_iou": 0.5,
        "checkpoints": {name: str(path) for name, path in checkpoints.items()},
        "classes": dataset.class_names,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    rows, curves = [], {}
    for name in names:
        kind = RUNS[name][2]
        model = load_model(kind, checkpoints[name], dataset.class_names, device)
        folder = output / name
        folder.mkdir()
        runners = {"pytorch": lambda rgb: pytorch_forward(model, rgb, device)}
        if split == "test":
            example, _ = preprocess(dataset.images[0], kind)
            pytorch_forward(model, example, device)
            synchronize(device)
            onnx_path = folder / "model.onnx"
            print(f"{name}: exporting ONNX", flush=True)
            export_onnx(model, onnx_path, example)
            runners["onnx"] = onnx_runner(onnx_path, threads, device)
        for backend, run in runners.items():
            print(f"{name}: evaluating {split} with {backend}", flush=True)
            predictions, timings = predict_split(run, dataset, kind, warmup, device)
            metrics, details = summarize(ground_truth, predictions, confidence)
            rows.append({"model": name, "backend": backend, **metrics, **timings})
            (folder / f"{backend}_predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
            (folder / f"{backend}_errors_and_ap.json").write_text(
                json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
            if backend == "pytorch":
                curves[name] = details["curve"]
                save_examples(dataset, ground_truth, details, folder)
        del runners, model
        torch.cuda.empty_cache()
    write_csv(output / "metrics.csv", rows)
    save_curves(output, curves)
    print(output, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", choices=COMPARISONS, default="test")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="MODEL=PATH")
    args = parser.parse_args()
    overrides = {}
    for override in args.checkpoint:
        name, separator, path = override.partition("=")
        if not separator or not path or name not in COMPARISONS[args.comparison]:
            parser.error(f"Expected one of {', '.join(COMPARISONS[args.comparison])} followed by =PATH.")
        overrides[name] = Path(path)
    try:
        run_comparison(args.comparison, args.threads, args.warmup, args.confidence,
                       args.device, args.output, overrides)
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
