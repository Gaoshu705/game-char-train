"""
YOLO 训练脚本 - 游戏角色识别
"""
import sys
import argparse
import warnings
from pathlib import Path

import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_config, setup_logging, check_environment, resolve_path
from src.yolo_models import configured_model, resolve_model, select_model


def train(config_path: str = "config/train_config.yaml", *, model=None, on_epoch_end=None):
    """
    执行 YOLO 目标检测训练

    Args:
        config_path: 训练配置文件路径（相对路径基于项目根目录）
        model: 本次训练使用的模型文件，覆盖配置中的模型和断点续训设置
        on_epoch_end: 可选的界面进度和停止回调，接收当前 trainer
    """
    config_path = resolve_path(config_path)
    config = load_config(config_path)
    if model is not None:
        select_model(config, model)
    model_name = configured_model(config)
    model_path = resolve_model(model_name)

    project_dir = str(resolve_path(config.get("project", "runs/train")))
    logger = setup_logging(
        str(resolve_path(config.get("project", "runs/train"), "logs")),
        config.get("name", "game_char_train"),
    )

    logger.info("=" * 60)
    logger.info(f"游戏角色识别 - YOLO 训练 · {Path(model_name).name}")
    logger.info("=" * 60)

    data_yaml = str(resolve_path(config.get("data", "data/dataset.yaml")))

    if not Path(data_yaml).exists():
        logger.error(f"数据集配置文件不存在: {data_yaml}")
        logger.info("请先创建数据集并运行 scripts/prepare_data.py")
        return

    with open(data_yaml, "r", encoding="utf-8") as f:
        data_config = yaml.safe_load(f)

    num_classes = data_config.get("nc", 7)
    class_names = data_config.get("names", {})
    logger.info(f"类别数量: {num_classes}")
    logger.info(f"类别列表: {class_names}")

    if model_path.endswith(".pt") and not Path(model_path).is_file():
        logger.info(f"首次使用，下载预训练权重到 {model_path}")
    logger.info(f"加载模型: {model_path}")
    detector = YOLO(model_path)
    if detector.task != "detect":
        raise ValueError(f"请选择目标检测模型，当前模型任务为 {detector.task}")

    train_args = {
        "data": data_yaml,
        "epochs": config.get("epochs", 100),
        "batch": config.get("batch", 16),
        "imgsz": config.get("imgsz", 640),
        "patience": config.get("patience", 20),
        "save": config.get("save", True),
        "save_period": config.get("save_period", 10),
        "optimizer": config.get("optimizer", "AdamW"),
        "lr0": config.get("lr0", 0.001),
        "lrf": config.get("lrf", 0.01),
        "momentum": config.get("momentum", 0.937),
        "weight_decay": config.get("weight_decay", 0.0005),
        "hsv_h": config.get("hsv_h", 0.015),
        "hsv_s": config.get("hsv_s", 0.7),
        "hsv_v": config.get("hsv_v", 0.4),
        "degrees": config.get("degrees", 0.0),
        "translate": config.get("translate", 0.1),
        "scale": config.get("scale", 0.5),
        "shear": config.get("shear", 0.0),
        "perspective": config.get("perspective", 0.0),
        "flipud": config.get("flipud", 0.0),
        "fliplr": config.get("fliplr", 0.5),
        "mosaic": config.get("mosaic", 1.0),
        "mixup": config.get("mixup", 0.0),
        "copy_paste": config.get("copy_paste", 0.0),
        "device": config.get("device", 0),
        "workers": config.get("workers", 8),
        "cache": config.get("cache", False),
        "amp": config.get("amp", True),
        "half": config.get("half", False),
        "project": project_dir,
        "name": config.get("name", "game_char_train"),
        "exist_ok": config.get("exist_ok", False),
        "pretrained": config.get("pretrained", True),
        "resume": bool(config.get("resume", False)),
        "plots": config.get("plots", True),
        "val": config.get("val", True),
        "nbs": config.get("nbs", 64),
        "close_mosaic": config.get("close_mosaic", 10),
    }

    if on_epoch_end is not None:
        detector.add_callback("on_train_epoch_end", on_epoch_end)

    logger.info("训练参数:")
    for k, v in train_args.items():
        logger.info(f"  {k}: {v}")

    logger.info("\n开始训练...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = detector.train(**train_args)

    logger.info("\n训练完成！")
    logger.info(f"最佳模型: {results.save_dir / 'weights' / 'best.pt'}")

    # train() 已在所选设备上完成最终验证，直接使用该轮的检测指标。
    if hasattr(results, "box"):
        logger.info("验证结果:")
        box = results.box
        logger.info(f"  mAP50: {box.map50:.4f}")
        logger.info(f"  mAP50-95: {box.map:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="训练游戏角色识别 YOLO 模型"
    )
    parser.add_argument(
        "--config", type=str, default="config/train_config.yaml",
        help="训练配置文件路径"
    )
    parser.add_argument(
        "--model", help="本次训练使用的权重或模型结构，例如 yolo26n.pt、yolo11s.yaml"
    )
    parser.add_argument(
        "--check_env", action="store_true",
        help="检查运行环境"
    )
    args = parser.parse_args()

    if args.check_env:
        check_environment()
        return

    train(args.config, model=args.model)


if __name__ == "__main__":
    main()
