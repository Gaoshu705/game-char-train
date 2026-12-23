"""GUI 和命令行共用的 YOLO 目标检测模型预设。"""
from src.utils import resolve_path


DEFAULT_MODEL = "yolov8n.pt"
MODEL_SIZES = {
    "YOLOv5u": "nsmlx",
    "YOLOv8": "nsmlx",
    "YOLOv9": "tsmce",
    "YOLOv10": "nsmblx",
    "YOLO11": "nsmlx",
    "YOLO12": "nsmlx",
    "YOLO26": "nsmlx",
}


def preset_file(version: str, size: str, pretrained: bool) -> str:
    if len(size) != 1 or size not in MODEL_SIZES.get(version, ""):
        raise ValueError(f"{version} 不支持模型规模 {size}")
    # YOLOv5u 的权重名为 yolov5nu.pt，结构名为 yolov5n.yaml。
    stem = version.lower().removesuffix("u") + size
    if not pretrained:
        return stem + ".yaml"
    return stem + ("u.pt" if version == "YOLOv5u" else ".pt")


PRESETS = {
    preset_file(version, size, pretrained): (version, size, pretrained)
    for version, sizes in MODEL_SIZES.items()
    for size in sizes
    for pretrained in (True, False)
}


def configured_model(config: dict) -> str:
    """续训时优先显示实际加载的检查点。"""
    resume = config.get("resume")
    if isinstance(resume, str) and resume:
        return resume
    name = config.get("model", DEFAULT_MODEL)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("训练配置中的 model 必须是模型文件名或路径")
    name = name.strip()
    if name in PRESETS and config.get("pretrained") is False and not resume:
        version, size, _ = PRESETS[name]
        return preset_file(version, size, False)
    return name


def select_model(config: dict, name: str):
    """显式切换模型时避免旧的续训路径或预训练权重覆盖选择。"""
    name = name.strip()
    config.update(model=name, resume=False, pretrained=name.lower().endswith(".pt"))


def resolve_model(name: str) -> str:
    """保留内置架构名，缺少的官方权重由 Ultralytics 下载到 models/。"""
    name = name.strip()
    path = resolve_path(name)
    if path.suffix.lower() not in (".pt", ".yaml", ".yml"):
        raise ValueError("请选择 YOLO 检测权重 (.pt) 或模型结构 (.yaml)")
    if path.is_file():
        return str(path)
    if name in PRESETS:
        return str(resolve_path("models", name)) if name.endswith(".pt") else name
    raise FileNotFoundError(f"找不到模型文件 {path}，请检查路径或选择内置版本")
