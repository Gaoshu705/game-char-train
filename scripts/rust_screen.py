"""Build and launch the native Windows overlay from the existing CLI and GUI."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "rust-overlay"
TARGET = CRATE / "target"
RELEASE = TARGET / "release"
EXE = RELEASE / "yolo-overlay.exe"
BEST = "runs/train/game_char_train/weights/best.pt"
RTX_WHEEL = "tensorrt_rtx_cu12_libs-1.4.0.76-py3-none-win_amd64.whl"
RTX_SHA256 = "5ad088888bd1b8aa2c513ced53677e4f820abffbb28882c4ce5c05f57a8c783d"
CRT_SHA256 = "9135b03c0df53c7a0aa9bef7230a1c2ff4263a0ee7baa7e419d034f484f6bb56"


def _extract(package, checksum, files):
    with package.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != checksum:
        raise RuntimeError(f"下载的依赖校验失败 {package}")
    with ZipFile(package) as archive:
        for name, dest in files.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, dest.open("wb") as output:
                shutil.copyfileobj(source, output)


def _install_rtx():
    wheel = TARGET / "wheels" / RTX_WHEEL
    if not wheel.is_file():
        subprocess.run([
            sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
            "--dest", str(wheel.parent), "tensorrt-rtx-cu12-libs==1.4.0.76",
        ], check=True)
    _extract(wheel, RTX_SHA256, {
        "tensorrt_rtx_libs/tensorrt_rtx_1_4.dll": RELEASE / "tensorrt_rtx_1_4.dll",
        "tensorrt_rtx_libs/tensorrt_onnxparser_rtx_1_4.dll": RELEASE / "tensorrt_onnxparser_rtx_1_4.dll",
        "tensorrt_rtx_cu12_libs-1.4.0.76.dist-info/LICENSE.txt": RELEASE / "TensorRT-RTX-LICENSE.txt",
    })


def _install_msvc_compat():
    # MSVC 14.43 lacks two STL functions referenced by the ONNX Runtime static library.
    name = "Microsoft.VC.14.44.17.14.CRT.x64.Store.base.vsix"
    package = TARGET / "msvc" / name
    if not package.is_file():
        url = ("https://download.visualstudio.microsoft.com/download/pr/"
               f"67cf767c-5e71-47c2-a54a-cd5631e28942/{CRT_SHA256}/{name}")
        package.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=90) as source, package.open("wb") as output:
            shutil.copyfileobj(source, output)
    _extract(package, CRT_SHA256, {
        "Contents/VC/Tools/MSVC/14.44.35207/lib/x64/msvcprt.lib": package.parent / "msvcprt.lib",
    })


def build(rtx=False, compat=False):
    if sys.platform != "win32":
        raise RuntimeError("Rust 屏幕检测需要 Windows x64")
    if compat:
        _install_msvc_compat()
    subprocess.run(["cargo", "build", "--locked", "--release", "--target-dir", str(TARGET)],
                   cwd=CRATE, check=True)
    if rtx:
        _install_rtx()
    (RELEASE / "python-path.txt").write_text(sys.executable, encoding="utf-8")
    print(f"Rust 检测程序已就绪 {EXE}")


def launch(model, conf, iou, monitor, fps, device, imgsz, *, fp32=False, frames=None,
           gui=False, test_overlay=False):
    if not EXE.is_file():
        raise RuntimeError("请先执行 python scripts/rust_screen.py --build --rtx 编译程序"
                           "（无 NVIDIA RTX 显卡时去掉 --rtx）")
    cmd = [str(EXE), "--monitor", str(monitor)]
    if test_overlay:
        cmd.append("--test-overlay")
    else:
        cmd.extend(["--model", str((ROOT / model).resolve()), "--conf", str(conf),
                    "--iou", str(iou), "--fps", str(fps), "--device", device,
                    "--imgsz", str(imgsz)])
        if fp32:
            cmd.append("--fp32")
        if frames is not None:
            cmd.extend(["--frames", str(frames)])
    kwargs = {}
    if gui:
        cmd.append("--stop-on-eof")
        kwargs.update(stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
    env = os.environ.copy()
    if not (RELEASE / "python-path.txt").is_file() or os.environ.get("CONDA_DEFAULT_ENV") == "yolo-game":
        env.setdefault("YOLO_PYTHON", sys.executable)
    return subprocess.Popen(cmd, cwd=ROOT, env=env, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建 Rust YOLO 屏幕检测程序")
    parser.add_argument("--build", action="store_true", required=True, help="编译 release 版本")
    parser.add_argument("--rtx", action="store_true", help="额外安装 TensorRT RTX 运行库到程序目录")
    parser.add_argument("--compat-msvc", action="store_true", help="为旧版 MSVC 准备 14.44 链接库")
    options = parser.parse_args()
    build(options.rtx, options.compat_msvc)
