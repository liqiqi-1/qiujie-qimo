"""IDE entry point for the final four-model test-set evaluation."""

from src.training.yolov3 import RESULTS
from src.evaluation.unified_test import run_comparison


OUTPUT = RESULTS / "评估_test_GPU_最终"


def _evaluation_finished() -> bool:
    return all((OUTPUT / filename).is_file() and (OUTPUT / filename).stat().st_size
               for filename in ("protocol.json", "metrics.csv", "curves.png"))


def main() -> None:
    if _evaluation_finished():
        print(f"已存在完整评估结果，跳过评估：{OUTPUT}", flush=True)
    else:
        print("开始最终测试集评估：PyTorch、ONNX Runtime、误检漏检和速度", flush=True)
        run_comparison(
            "test",
            threads=4,
            warmup=5,
            confidence=0.25,
            device_name="cuda:0",
            output=OUTPUT,
        )


if __name__ == "__main__":
    main()
