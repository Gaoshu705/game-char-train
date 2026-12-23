"""Convert a trusted Ultralytics .pt once. Rust embeds this script for model import."""
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile


def export(source, height, width, precision="fp32"):
    source = Path(source).resolve(strict=True)
    digest = hashlib.sha256()
    with source.open("rb") as weights:
        for block in iter(lambda: weights.read(1024 * 1024), b""):
            digest.update(block)
    cache = Path("runs/onnx").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    suffix = "-fp16" if precision == "fp16" else ""
    target = cache / f"{source.stem}-{digest.hexdigest()[:16]}-{width}x{height}{suffix}-v1.onnx"
    if target.is_file():
        return target
    if precision == "fp16":
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16
        from onnxruntime.transformers.onnx_model import OnnxModel
        base = export(source, height, width)
        graph = convert_float_to_float16(onnx.load(str(base)), keep_io_types=True)
        OnnxModel(graph).topological_sort()
        onnx.checker.check_model(graph)
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            converted = Path(folder) / "model.onnx"
            onnx.save(graph, str(converted))
            os.replace(converted, target)
        return target

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    try:
        import onnx
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(f"{exc}\n请在 yolo-game 环境安装 ultralytics 和 onnx，再导入 .pt。") from exc

    # Ultralytics writes next to the weights. Never overwrite the user's own ONNX.
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        staged = shutil.copyfile(source, Path(folder) / "model.pt")
        model = YOLO(str(staged))
        if model.task != "detect":
            raise SystemExit(f"只支持 YOLO 目标检测模型，当前任务为 {model.task}")
        result = model.export(format="onnx", imgsz=[height, width], device="cpu",
                              batch=1, dynamic=False, simplify=False, opset=17)
        onnx.checker.check_model(str(result))
        os.replace(result, target)
    return target


if __name__ == "__main__":
    # The last line of stdout is the UTF-8 path consumed by the Rust loader.
    print(export(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:]))
